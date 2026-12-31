"""Finite-window Fourier coefficients from events and the physical state equation."""

import math
from collections import defaultdict
from collections.abc import Iterable
from functools import cache
from pathlib import Path

import numpy as np
from numba import njit
from scipy.linalg import expm

from socd.sim import Trace, _events
from socd.sim._batch import offsets
from socd.sim.model import Matrix, real
from socd.sim.switching import _dynamics

from ._windows import Windows


@njit(cache=True, nogil=True)
def _integrate(edges, bounds, levels, start, end, frequencies, result, lo, hi):
    for i in range(lo, hi):
        duration = end[i] - start[i]
        a, b = bounds[i], bounds[i + 1]
        a += np.searchsorted(edges[a:b], start[i], side="right")
        for k in range(frequencies.shape[1]):
            total = 0j
            w = math.pi * frequencies[i, k]
            left = 0.0
            level = levels[i] if (a - bounds[i]) % 2 == 0 else -levels[i]
            for j in range(a, b + 1):
                right = edges[j] - start[i] if j < b else duration
                width = right - left
                area = level * (math.sin(w * width) / w if w else width)
                angle = w * (left + right)
                total += area * complex(math.cos(angle), -math.sin(angle))
                left, level = right, -level
            result[i, k] = total / duration


@cache
def _kernel(device):
    import cupy as cp

    return cp.RawKernel(Path(__file__).with_name("spectrum.cu").read_text(), "integrate")


def _bridge(windows, ids, f):
    groups = defaultdict(list)
    for j, i in enumerate(ids):
        ref = windows.device[i]
        groups[None if ref is None else id(ref[0])].append(j)
    out = np.empty(f.shape, complex)
    for key, group in groups.items():
        ix = ids[group]
        rows = [windows.rows[i] for i in ix]
        levels = np.array([r.initial_state.bridge for r in rows], float)
        start, end = windows.start[ix], windows.end[ix]
        hz = f[group]
        if key is None:
            edges = [r.switching_times_s for r in rows]
            args = (
                np.concatenate(edges),
                offsets(edges),
                levels,
                start,
                end,
                hz,
                np.empty_like(hz, dtype=complex),
            )
            windows.parallel(lambda a, b, args=args: _integrate(*args, a, b), len(ix))
            out[group] = args[-1]
        else:
            import cupy as cp

            events = windows.device[ix[0]][0]
            meta = np.column_stack(
                (
                    [windows.device[i][1] for i in ix],
                    [len(t.switching_times_s) for t in rows],
                    levels,
                    start,
                    end,
                )
            )
            with events.device:
                values = cp.empty(hz.shape, cp.complex128)
                _kernel(events.device.id)(
                    (hz.size,),
                    (128,),
                    (
                        events,
                        np.int32(events.shape[1]),
                        cp.asarray(meta),
                        cp.asarray(hz, order="C"),
                        np.int32(hz.shape[1]),
                        values,
                    ),
                )
                out[group] = values.get()
    return out


def _drive(rows, start, duration, f):
    result = np.zeros(f.shape, complex)
    tones = defaultdict(list)
    for i, t in enumerate(rows):
        m = t.initial_state.loop._system
        column = 2 if isinstance(m, Matrix) and m.measurement is not None else 1
        steps = t._steps
        for j, (at, level) in enumerate(zip(steps[:, 0], steps[:, column], strict=True)):
            if not level:
                continue
            a = max(at - start[i], 0.0)
            b = steps[j + 1, 0] - start[i] if j + 1 < len(steps) else duration[i]
            if b > a:
                result[i] += (
                    level
                    * (b - a)
                    / duration[i]
                    * np.sinc(f[i] * (b - a))
                    * np.exp(-1j * np.pi * f[i] * (a + b))
                )
        for j, tone in enumerate(t.initial_state.tones):
            tones[j].append((i, tone))
    for group in tones.values():
        ix = [i for i, _ in group]
        hz, amp, phase = np.array([(t.frequency_hz, t.amplitude, t.phase_rad) for _, t in group]).T
        phase = phase + 2 * np.pi * hz * start[ix]
        for sign in (1, -1):
            bins = (f[ix] - sign * hz[:, None]) * duration[ix, None]
            result[ix] += (
                (-0.5j * sign * amp[:, None])
                * np.sinc(bins)
                * np.exp(1j * (sign * phase[:, None] - np.pi * bins))
            )
    return result


def _initial(trace, start):
    op, c, d, x, meter = _dynamics(trace.initial_state)
    if start:
        # Replay to one boundary only. No new comparator decisions are made.
        _events.sample_matrix(
            op,
            c,
            d,
            meter,
            x,
            trace.initial_state.bridge,
            trace.switching_times_s,
            trace._steps,
            np.array([start]),
        )
    return op, x, meter


def _resonant(trace, start, s, op, x, meter):
    """At a pole (including integrator DC), integrate y directly as one extra state."""
    steps, switches = trace._steps, trace.switching_times_s
    boundaries = np.union1d(switches, steps[:, 0])
    ends = np.r_[boundaries[(boundaries > start) & (boundaries < trace.duration_s)], trace.duration_s]
    aug = np.zeros((len(op) + 1,) * 2, complex)
    aug[:-1, :-1] = op
    aug[-1, :-1], aug[-1, -1] = meter, s
    z = np.r_[x, 0j, 0j, 0j]
    at = start
    for end in ends:
        k = np.searchsorted(switches, at, side="right")
        z[-3] = trace.initial_state.bridge if not k else trace.switching_levels[k - 1]
        z[-2] = steps[np.searchsorted(steps[:, 0], at, side="right") - 1, 2]
        z = expm(aug * (end - at)) @ z
        at = end
    duration = trace.duration_s - start
    return z[-1] * np.exp(-s * duration) / duration


def _output(windows, rows, start, duration, f, bridge, drive):
    groups = defaultdict(list)
    result = np.empty_like(bridge)
    for i, t in enumerate(rows):
        m = t.initial_state.loop._system
        row = m.measurement
        result[i] = row[-2] * bridge[i] + row[-1] * drive[i]
        if row[:-2].any():
            groups[len(m.b)].append(i)

    for n, group in groups.items():
        # Replay each starting boundary just once, then solve the transposed
        # resolvent once per distinct (circuit, line), not per excitation.
        initial = [None] * len(group)

        def replay(a, b, group=group, initial=initial):
            for k in range(a, b):
                i = group[k]
                initial[k] = _initial(rows[i], start[i])

        windows.parallel(replay, len(group))
        x = np.stack([v[1][:n] for v in initial])
        ix = np.asarray(group)
        models = [rows[i].initial_state.loop._system for i in group]
        identities = np.array([id(m) for m in models])
        _, first, circuit = np.unique(identities, return_index=True, return_inverse=True)
        systems = [models[k] for k in first]
        poles = np.stack([rows[ix[k]].initial_state.loop.poles for k in first])
        hz, inverse = np.unique(f[ix], return_inverse=True)
        s = 2j * np.pi * hz
        # The adjoint includes no conjugation. Share each (system, frequency)
        # solve even across windows with different initial states and durations.
        keys, lookup = np.unique(circuit[:, None] * len(s) + inverse, return_inverse=True)
        system, line = np.divmod(keys, len(s))
        distance = np.full(len(keys), np.inf)
        for p in poles.T:
            np.minimum(distance, abs(s[line] - p[system]), out=distance)
        near = distance[lookup] * duration[ix, None] < 1e-6
        regular = np.unique(lookup[~near])
        gain = np.zeros((len(keys), n), complex)
        block = max(1, (1 << 20) // (n * n))
        a = np.stack([m.a.T for m in systems])
        c = np.stack([m.measurement[:-2] for m in systems])
        for j in range(0, len(regular), block):
            k = regular[j : j + block]
            which = system[k]
            matrix = s[line[k], None, None] * np.eye(n) - a[which]
            gain[k] = np.linalg.solve(matrix, c[which, :, None])[..., 0]
        final = np.stack([rows[i].final_state.x / m.scale for i, m in zip(group, models, strict=True)])
        b = np.stack([m.b for m in models])[:, None, :]
        u = np.stack([m.input_b for m in models])[:, None, :]
        width = max(1, (1 << 20) // (n * len(ix)))
        for j in range(0, f.shape[1], width):
            col = slice(j, j + width)
            decay = np.exp(-s[inverse[:, col]] * duration[ix, None])
            rhs = (x[:, None, :] - decay[..., None] * final[:, None, :]) / duration[ix, None, None]
            rhs += bridge[ix, col, None] * b + drive[ix, col, None] * u
            result[ix, col] += np.einsum("ijk,ijk->ij", gain[lookup[:, col]], rhs)
        for k, j in zip(*np.nonzero(near), strict=True):
            i = ix[k]
            result[i, j] = _resonant(rows[i], start[i], s[inverse[k, j]], *initial[k])
    return result


def check_signal(rows, signal):
    """Reject an impossible request before inspecting any result."""
    if signal not in ("drive", "bridge", "output"):
        raise ValueError("signal must be bridge, drive or output")
    if signal == "output":
        for t in rows:
            m = t.initial_state.loop._system
            if not isinstance(m, Matrix) or m.measurement is None:
                raise ValueError("output requires Loop.from_ports")


def _spectrum(windows, ids, f, signal):
    if signal != "drive":
        result = _bridge(windows, ids, f)
    if signal != "bridge":
        rows = [windows.rows[i] for i in ids]
        start = windows.start[ids]
        duration = windows.end[ids] - start
        drive = _drive(rows, start, duration, f)
        result = drive if signal == "drive" else _output(windows, rows, start, duration, f, result, drive)
    if not np.isfinite(result).all():
        raise ArithmeticError("nonfinite spectrum")
    return result


def measure_spectrum(
    trace: Trace | Iterable[Trace], frequencies_hz, *, signal="bridge", start_s=0.0
) -> np.ndarray:
    """Return complex finite-window Fourier means, referenced to the window start.

    Frequencies are a shared vector in Hz. Negative, zero and repeated lines
    are allowed. A scalar trace returns (F,), a collection returns (N, F).
    Select bridge, drive or output (requires a two-port model). All traces
    must be complete. Supply a scalar start in seconds or one per trace.
    """
    windows = Windows(trace, start_s)
    check_signal(windows.rows, signal)
    if not windows.complete.all():
        raise ValueError("spectrum requires a complete trace")
    f = np.atleast_1d(real(frequencies_hz, "frequencies_hz"))
    if f.ndim != 1:
        raise ValueError("need a frequency vector")
    unique, inverse = np.unique(f, return_inverse=True)
    ids = np.arange(len(windows.rows))
    values = _spectrum(windows, ids, np.broadcast_to(unique, (len(ids), len(unique))), signal)
    return values[0, inverse] if windows.scalar else values[:, inverse]
