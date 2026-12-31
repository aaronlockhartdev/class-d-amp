"""Compare production routing to forced matrix switching on CUDA."""

from statistics import median
from time import perf_counter
from unittest.mock import patch

import cupy as cp
import numpy as np
from reference_loops import NCORE, cascade, figure2, reconstructed
from scipy.signal import tf2ss

from socd.sim import Loop, Status, Switching, Tone, _basis
from socd.sim._cuda import trajectories


def modal_batch(rows, duration, settings, n, propagate=trajectories):
    # Homogeneous batch, zero DC, no drive steps. The last pairs of states generate sine inputs.
    assert all(len(r.steps) == 1 and r.steps[0, 2] == 0 for r in rows)
    op = np.stack([r.operator for r in rows])
    x = np.stack([r.x for r in rows])
    c = np.stack([r.c for r in rows])
    a = op[:, :n, :n]
    p, v = np.linalg.eig(a)
    if np.any(p.real >= 0) or np.any(np.linalg.cond(v) >= 1e5):
        raise ValueError("nondecaying or ill-conditioned modes")
    # Scale eigenvectors so each dynamic coordinate satisfies z' = p (z - bridge).
    basis = v * (-np.linalg.solve(v, op[:, :n, -2:-1])[:, :, 0] / p)[:, None, :]
    if np.any(np.linalg.cond(basis) >= 1e5):
        raise ValueError("weak or absent bridge coupling")
    # Add the forced response of the physical states to each complex tone generator.
    omega = 1j * np.diagonal(op[:, n:-2:2, n + 1 : -2 : 2], axis1=1, axis2=2)
    tone = x[:, n::2] - 1j * x[:, n + 1 :: 2]
    poles = np.column_stack((p, omega))
    weights = (c[:, None, :n] @ basis)[:, 0]
    if tone.size:
        forced = np.linalg.solve(
            omega[:, :, None, None] * np.eye(n) - a[:, None], op[:, :n, n:-2:2].transpose(0, 2, 1)[..., None]
        )[..., 0].transpose(0, 2, 1)
        x[:, :n] -= (forced @ tone[..., None])[..., 0].real
        weights = np.column_stack((weights, c[:, n::2] + (c[:, None, :n] @ forced)[:, 0]))
    z = np.linalg.solve(basis, x[:, :n, None])[:, :, 0]
    initial = np.column_stack((z, tone))
    jobs = [
        r._replace(operator=poles[i], c=weights[i].astype(complex, copy=False), x=initial[i])
        for i, r in enumerate(rows)
    ]
    results = list(propagate(jobs, duration, settings))
    transform = np.concatenate((basis, forced), axis=2) if tone.size else basis
    final = (transform @ np.stack([r[5] for r in results])[..., None])[..., 0].real
    return [r._replace(x=final[i]) for i, r in enumerate(results)]


def compare(label, loops, duration, tones=()):
    engine = Switching(backend="cuda")

    def run(auto, initial=None):
        args = {"tones": tones if initial is None else None, "initial": initial}
        if auto:
            return engine.batch(loops, duration, **args)
        with patch.object(_basis, "_decompose", lambda m: None):
            return engine.batch(loops, duration, **args)

    dense, trial = run(False), run(True)
    worst = 0.0
    for left, right in zip(dense, trial, strict=True):
        assert left.status == right.status == Status.OK
        assert left.final_state.bridge == right.final_state.bridge
        for a, b in (
            (left.comparator_times_s, right.comparator_times_s),
            (left.switching_times_s, right.switching_times_s),
            (left.final_state.pending_s, right.final_state.pending_s),
        ):
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)
            worst = max(worst, np.max(abs(a - b), initial=0.0))
        np.testing.assert_allclose(left.final_state.x, right.final_state.x, rtol=1e-7, atol=1e-12)
    measured = dense[0].sample(2e6).output
    if measured is not None:
        np.testing.assert_allclose(measured, trial[0].sample(2e6).output, rtol=0, atol=1e-8)
    resumed = run(True, [t.final_state for t in trial])
    for left, right in zip(run(False, [t.final_state for t in dense]), resumed, strict=True):
        assert left.status == right.status == Status.OK
        np.testing.assert_allclose(left.switching_times_s, right.switching_times_s, rtol=0, atol=1e-12)
    samples = [[], []]
    for rep in range(7):
        for i in (rep % 2, 1 - rep % 2):
            cp.cuda.runtime.deviceSynchronize()
            start = perf_counter()
            run(i)
            cp.cuda.runtime.deviceSynchronize()
            samples[i].append(1000 * (perf_counter() - start))
    before, after = map(median, samples)
    print(
        f"{label}, {len(loops)} × {duration * 1000:g} ms, {len(tones)} tones: "
        f"matrix {before:.2f} ms, auto {after:.2f} ms ({before / after:.2f}×), max Δt {worst:.2g} s",
        flush=True,
    )


def main():
    num, den = figure2(4)
    ss = tf2ss(num.coef[::-1], den.coef[::-1])
    for count, dt in [(256, 1e-4), (256, 5e-4), (256, 3e-3), (1024, 1e-5), (1024, 1e-4), (1024, 1e-3)]:
        fig = [Loop.from_state_space(*ss, delay=d) for d in np.linspace(150e-9, 160e-9, count)]
        compare("Fig. 2", fig, dt)
    num, den, _ = reconstructed(NCORE)
    a, b, c, _ = tf2ss(num[::-1], den[::-1])
    ports = [
        Loop.from_ports(a, np.column_stack((b, 0 * b)), np.vstack((c, c)), [[0, -1], [0, 0]], delay=d)
        for d in np.linspace(170e-9, 175e-9, 256)
    ]
    pair = (Tone(19000, 0.01), Tone(20000, 0.01))
    for tones in ((), (Tone(1000, 0.08),), pair):
        compare("Ncore ports", ports, 5e-4, tones)
    coupled = [
        Loop.from_ports(
            [[-1e5, 0], [2e5, -2e5]], [[1e5, 0], [0, 1e4]], [[0, 1], [1, 0]], [[0, -1], [0, 0]], delay=d
        )
        for d in np.linspace(0.9e-6, 1.1e-6, 256)
    ]
    compare("Coupled ports", coupled, 1e-3, pair)
    for order in (3, 6, 12):
        compare(f"Cascade {order}", [cascade(order)[0]] * 256, 5e-4)


if __name__ == "__main__":
    main()
