"""Per-batch switching basis selection. Public state coordinates never change."""

from collections import defaultdict
from dataclasses import replace

import numpy as np

from ._backend import Trajectory
from ._events import Status
from .model import Modes


def _accurate(error, scale):
    # Check values, not floating-point flags: some BLAS set those spuriously. NaN compares False.
    bound = np.max(scale, axis=-1)
    return np.isfinite(bound) & (np.max(abs(error), axis=-1) <= 1e-12 * bound)


def _eligible(m, steps):
    """Diagonal form needs coupled states, continuous feedback and at most one level at a dynamic port."""
    return m.b.size >= 2 and not m.d and (len(steps) == 1 or not (steps[:, 2].any() and m.input_b.any()))


def _solve(a, b):
    return np.linalg.solve(a, b[..., None])[..., 0]


def _decompose(systems):
    """Stacked eigendecompositions of equal-order systems, with a mask of the trustworthy ones."""
    a, b, c, port = (np.stack([getattr(m, k) for m in systems]) for k in ("a", "b", "c", "input_b"))
    eye = np.eye(b.shape[1])
    p, v = np.linalg.eig(a)
    valid = np.all(p.real < 0, axis=1) & (np.linalg.cond(v) < 1e5)
    # Placeholders keep a singular member from failing the whole stack.
    p[~valid], v[~valid] = -1.0, eye
    # Normalize each coordinate to z' = p (z - bridge). Unreachable modes stay in matrix form.
    basis = v * (-_solve(v, b) / p)[:, None, :]
    valid &= np.linalg.cond(basis) < 1e5
    basis[~valid] = eye
    weights = (c[:, None, :] @ basis)[:, 0]
    # Reject severe residue cancellation even with a well-conditioned eigenbasis.
    probe = np.column_stack((np.zeros(len(p)), abs(p)))
    response = np.sum(p[:, None] / (p[:, None] - 1j * probe[..., None]) * weights[:, None], axis=-1)
    total = np.sum(abs(weights), axis=1)
    valid &= (total > 0) & (total <= 100 * np.max(abs(response), axis=1))
    scaled = basis * p[:, None, :]
    valid &= _accurate(a @ basis - scaled, abs(a) @ abs(basis) + abs(scaled)).all(axis=1)
    valid &= _accurate(np.sum(scaled, axis=2) + b, np.sum(abs(scaled), axis=2) + abs(b))
    valid &= _accurate(_solve(basis.swapaxes(1, 2), weights) - c, abs(c))
    return valid, p, basis, weights, _solve(basis, port)


def _convert(systems, decomposition, states, levels, circuit):
    """Diagonal coordinates for each state. circuit maps states to systems.

    levels holds the constant input of each dynamic drive port. Its forced
    response only moves the equilibrium, which the comparator sees as a threshold.
    """
    good, p, basis, weights, drive = (x[circuit] for x in decomposition)
    systems = [systems[k] for k in circuit]
    x = np.stack([s.x / m.scale for s, m in zip(states, systems, strict=True)])
    valid = good.copy()
    a, port = np.stack([m.a for m in systems]), np.stack([m.input_b for m in systems])
    forced, offset = None, np.zeros_like(x)
    rows = np.flatnonzero(levels * port.any(axis=1))
    if len(rows):
        # Solve in diagonal form, then check the physical equilibrium equation.
        offset[rows] = -np.sum(basis[rows] * (drive / p)[rows, None], axis=2).real * levels[rows, None]
        moved, push = np.sum(a * offset[:, None], axis=2), port * levels[:, None]
        valid &= _accurate(moved + push, np.sum(abs(a) * abs(offset[:, None]), axis=2) + abs(push))
    particular = offset
    poles, c = p.astype(complex, copy=False), weights.astype(complex, copy=False)
    phasor = np.empty((len(x), 0))
    if states[0].tones:
        tones = np.array([[(t.frequency_hz, t.amplitude, t.phase_rad) for t in s.tones] for s in states])
        jw, amplitude = 2j * np.pi * tones[..., 0], tones[..., 1]
        phasor = -1j * np.exp(1j * tones[..., 2])
        direct = np.array([m.input_d if m.measurement is not None else -1.0 for m in systems])
        # Forced response of each tone through the drive port. Zero for pure comparator injection.
        port = port[:, None]
        forced = (drive[:, None] / (jw[..., None] - p[:, None])) @ basis.swapaxes(1, 2)
        moved = forced @ a.swapaxes(1, 2)
        ahead = jw[..., None] * forced
        size = abs(ahead) + abs(forced) @ abs(a).swapaxes(1, 2) + abs(port)
        valid &= _accurate(ahead - moved - port, size).all(axis=1)
        forced *= amplitude[..., None]
        particular = offset + np.sum(forced * phasor[..., None], axis=1).real
        feed = (
            np.sum(forced * np.stack([m.c for m in systems])[:, None], axis=-1) + direct[:, None] * amplitude
        )
        poles, c = np.concatenate((poles, jw), axis=1), np.concatenate((c, feed), axis=1)
    z = _solve(basis, x - particular)
    back = np.sum(basis * z[:, None], axis=2)
    size = np.sum(abs(basis) * abs(z[:, None]), axis=2) + abs(particular) + abs(x)
    valid &= _accurate(back + particular - x, size)
    initial = np.concatenate((z.astype(complex, copy=False), phasor), axis=1)
    valid &= np.isfinite(c).all(axis=1) & np.isfinite(initial).all(axis=1)
    shift = np.sum(offset * np.stack([m.c for m in systems]), axis=1)
    return valid, poles, c, initial, shift, basis, forced, offset


def _restore(x, basis, forced, offset):
    """Physical states followed by the (sin, cos) oscillator pairs of the matrix form."""
    n = basis.shape[1]
    tones = x[:, n:]
    physical = offset + np.sum(basis * x[:, None, :n], axis=2).real
    if forced is not None:
        physical += np.sum(tones[..., None] * forced, axis=1).real
    # Phasor -i exp(iφ) is sin φ - i cos φ.
    pairs = np.stack((tones.real, -tones.imag), axis=-1).reshape(len(x), -1)
    return np.concatenate((physical, pairs), axis=1)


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


def _diagonalize(states, steps, edges, rows):
    """Convert eligible rows of one state count. Return jobs by row and blocks to restore them."""
    systems = list({id(states[i].loop._system): states[i].loop._system for i in rows}.values())
    order = systems[0].b.size
    jobs, blocks = {}, []
    with np.errstate(all="ignore"):  # Every result is checked for size and accuracy instead.
        try:
            decomposition = _decompose(systems)
        except np.linalg.LinAlgError:
            return jobs, blocks
        lookup = {id(m): k for k, m in enumerate(systems)}
        groups = defaultdict(list)
        for i in rows:
            groups[len(states[i].tones)].append(i)
        width = max(1, (1 << 20) // order**2)
        for group in groups.values():
            for start in range(0, len(group), width):
                ids = group[start : start + width]
                chosen = [states[i] for i in ids]
                circuit = np.array([lookup[id(s.loop._system)] for s in chosen])
                levels = np.array([steps[i][0, 2] if len(steps[i]) == 1 else 0.0 for i in ids])
                valid, *converted, shift, basis, forced, offset = _convert(
                    systems, decomposition, chosen, levels, circuit
                )
                keep = np.flatnonzero(valid)
                if not len(keep):
                    continue
                for j in keep:
                    i, s = ids[j], chosen[j]
                    poles, c, x = (v[j] for v in converted)
                    control = steps[i]
                    if shift[j]:
                        control = control - [0.0, shift[j], 0.0]
                    jobs[i] = Trajectory(
                        poles, c, 0.0, s.loop.delay, x, s.bridge, s.pending_s, control, edges[i]
                    )
                forced = None if forced is None else forced[keep]
                blocks.append(([ids[j] for j in keep], basis[keep], forced, offset[keep]))
    return jobs, blocks


def simulate(states, steps, edges, duration, settings, device, prepare):
    """Group by state count, then restore the caller's order after any retries."""
    groups = defaultdict(list)
    modal, blocks, converted = {}, [], set()
    for i, state in enumerate(states):
        m = state.loop._system
        if isinstance(m, Modes):
            modal[i] = prepare(i)
        elif _eligible(m, steps[i]):
            groups[m.b.size].append(i)
    for rows in groups.values():
        jobs, parts = _diagonalize(states, steps, edges, rows)
        modal.update(jobs)
        converted.update(jobs)
        blocks.extend(parts)
    matrices = {i: prepare(i) for i in range(len(states)) if i not in modal}

    results = [None] * len(states)
    retried = set()
    if modal:
        trial = replace(settings, max_windows=min(64, settings.max_windows))
        for i, r in zip(modal, device.trajectories(list(modal.values()), duration, trial), strict=True):
            results[i] = r
        with np.errstate(all="ignore"):
            for ids, *block in blocks:
                physical = _restore(np.stack([results[i].x for i in ids]), *block)
                for i, x in zip(ids, physical, strict=True):
                    results[i] = results[i]._replace(x=x)
        for i, job in modal.items():
            r = results[i]
            if (
                r.status == Status.UNRESOLVED
                or not r.uncertainty <= settings.time_tol_s
                or not np.isfinite(r.x).all()
            ):
                retried.add(i)
                matrices[i] = prepare(i) if i in converted else _real_form(job)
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
