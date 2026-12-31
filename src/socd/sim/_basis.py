"""Per-batch switching basis selection. Public state coordinates never change."""

from collections import defaultdict
from dataclasses import replace

import numpy as np

from ._backend import Trajectory
from ._events import Status
from .model import Modes


def _accurate(error, scale):
    return np.max(abs(error), axis=-1) <= 1e-12 * np.max(scale, axis=-1)


def _decompose(m):
    p, v = np.linalg.eig(m.a)
    if np.any(p.real >= 0) or not np.linalg.cond(v) < 1e5:
        return None
    # Normalize each coordinate to z' = p (z - bridge). Unreachable modes stay in matrix form.
    basis = v * (-np.linalg.solve(v, m.b) / p)
    if not np.linalg.cond(basis) < 1e5:
        return None
    weights = m.c @ basis
    # Reject severe residue cancellation even with a well-conditioned eigenbasis.
    probe = np.r_[0.0, abs(p)]
    response = (p / (p - 1j * probe[:, None])) @ weights
    if not 0 < np.sum(abs(weights)) <= 100 * np.max(abs(response)):
        return None
    if not (
        np.all(_accurate(m.a @ basis - basis * p, abs(m.a) @ abs(basis) + abs(basis * p)))
        and _accurate(basis @ p + m.b, abs(basis) @ abs(p) + abs(m.b))
        and _accurate(np.linalg.solve(basis.T, weights) - m.c, abs(m.c))
    ):
        return None
    drive = np.linalg.solve(basis, m.input_b) if m.input_b.any() else None
    return p, basis, weights, drive


def _convert(m, decomposition, states, ids):
    p, basis, weights, drive = decomposition
    x = np.stack([states[i].x for i in ids]) / m.scale
    tones = [states[i].tones for i in ids]
    forced = None
    valid = np.ones(len(ids), dtype=bool)
    particular = 0.0
    if tones[0]:
        jw = 2j * np.pi * np.array([[t.frequency_hz for t in row] for row in tones])
        amplitude = np.array([[t.amplitude for t in row] for row in tones])
        phase = np.array([[t.phase_rad for t in row] for row in tones])
        phasor = -1j * np.exp(1j * phase)
        direct = m.input_d if m.measurement is not None else -1.0
        feed = direct * amplitude
        # Pure comparator injection needs no state correction or forced-response solve.
        if drive is not None:
            forced = (drive / (jw[..., None] - p)) @ basis.T
            valid = _accurate(
                jw[..., None] * forced - forced @ m.a.T - m.input_b,
                abs(jw[..., None] * forced) + abs(forced) @ abs(m.a.T) + abs(m.input_b),
            ).all(axis=1)
            forced *= amplitude[..., None]
            particular = (forced * phasor[..., None]).sum(axis=1).real
            feed = forced @ m.c + feed
    z = np.linalg.solve(basis, (x - particular).T).T
    valid &= _accurate(z @ basis.T + particular - x, abs(z) @ abs(basis.T) + abs(particular) + abs(x))
    poles = np.broadcast_to(p.astype(complex, copy=False), z.shape)
    c = np.broadcast_to(weights.astype(complex, copy=False), z.shape)
    if not tones[0]:
        return valid, poles, c, z.astype(complex, copy=False), None
    poles = np.column_stack((poles, jw))
    c = np.column_stack((c, feed))
    initial = np.column_stack((z, phasor))
    valid &= np.isfinite(c).all(axis=1) & np.isfinite(initial).all(axis=1)
    return valid, poles, c, initial, forced


def _real_form(job):
    """Real block equivalent for a native ZPK state, including its sine generators."""
    p, c = job.operator, job.c
    n = len(p)
    a = np.zeros((2 * n + 2, 2 * n + 2))
    i = np.arange(n)
    a[i, i] = a[n + i, n + i] = p.real
    a[i, n + i], a[n + i, i] = -p.imag, p.imag
    a[i, -2] = -p.real
    a[n + i, -2] = np.where(p.real != 0, -p.imag, 0.0)
    return job._replace(operator=a, c=np.r_[c.real, -c.imag], x=np.r_[job.x.real, job.x.imag])


def simulate(states, steps, edges, duration, settings, device, prepare):
    """Group by circuit and tone count, then restore the caller's order after any retries."""
    groups = defaultdict(list)
    modal, matrices, transforms = {}, {}, {}
    for i, state in enumerate(states):
        m = state.loop._system
        if isinstance(m, Modes):
            modal[i] = prepare(i)
        elif (
            m.b.size >= 2
            # On short traces the eigensolve can cost more than the switching it saves.
            and duration > (250e-6 if m.b.size == 2 else 100e-6)
            and not m.d
            and len(steps[i]) == 1
            and not steps[i][0, 2]
        ):
            groups[id(m), len(state.tones)].append(i)
        else:
            matrices[i] = prepare(i)

    bases = {}
    for (key, _), ids in groups.items():
        m = states[ids[0]].loop._system
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                if key not in bases:
                    bases[key] = None
                    bases[key] = _decompose(m)
                if bases[key] is not None:
                    valid, poles, c, initial, forced = _convert(m, bases[key], states, ids)
                    for j in np.flatnonzero(valid):
                        i = ids[j]
                        state = states[i]
                        modal[i] = Trajectory(
                            poles[j],
                            c[j],
                            0.0,
                            state.loop.delay,
                            initial[j],
                            state.bridge,
                            state.pending_s,
                            steps[i],
                            edges[i],
                        )
                        transforms[i] = bases[key][1], None if forced is None else forced[j]
        except (FloatingPointError, np.linalg.LinAlgError):
            pass  # Ill-scaled transformations use the original equations.
        for i in ids:
            if i not in modal:
                matrices[i] = prepare(i)

    results = [None] * len(states)
    retried = set()
    if modal:
        trial = replace(settings, max_windows=min(64, settings.max_windows))
        for i, r in zip(modal, device.trajectories(list(modal.values()), duration, trial), strict=True):
            if i in transforms:
                basis, forced = transforms[i]
                n = len(basis)
                with np.errstate(over="ignore", invalid="ignore"):
                    x = (basis @ r.x[:n]).real
                    tones = r.x[n:]
                    if forced is not None:
                        x += (tones @ forced).real
                # Phasor -i exp(iφ) is sin φ - i cos φ: the matrix form's oscillator pair.
                r = r._replace(x=np.r_[x, np.column_stack((tones.real, -tones.imag)).ravel()])
            if (
                r.status == Status.UNRESOLVED
                or not r.uncertainty <= settings.time_tol_s
                or not np.all(np.isfinite(r.x))
            ):
                retried.add(i)
                matrices[i] = prepare(i) if i in transforms else _real_form(modal[i])
            else:
                results[i] = r
    # Retry from the original physical state, together with directly routed rows.
    if matrices:
        for i, r in zip(
            matrices, device.trajectories(list(matrices.values()), duration, settings), strict=True
        ):
            if isinstance(states[i].loop._system, Modes):
                re, im = np.split(r.x, 2)
                r = r._replace(x=re + 1j * im)
            results[i] = r
    return results, retried
