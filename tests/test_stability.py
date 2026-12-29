import unittest
from unittest.mock import patch

import numpy as np
from scipy.linalg import expm
from test_adaptive import resonant_loop
from test_simulator import DELAY, DENOMINATOR, NUMERATOR

from experiments.reference_loops import (
    AES_FIRST,
    AES_SECOND,
    NCORE,
    fixture_loop,
    reconstructed,
)
from socd.sim import SolverOptions, SolveStatus, StabilityStatus

BAND = (1e3, 1e6)


def perturbed_radius(circuit, duty, frequency):
    """Independent real companion realization. Perturb and re-time both events."""
    num, den, delay = circuit
    n = len(den) - 1
    scale = (den[0] / den[-1]) ** (1 / n)
    a = den * scale ** np.arange(n + 1)
    matrix = np.eye(n, k=1)
    matrix[-1] = -a[:-1] / a[-1]
    c = np.pad(num * scale ** np.arange(len(num)), (0, n - len(num))) / den[0]
    equilibrium = np.eye(n)[0]

    def transition(t):
        return expm(matrix * (scale * t))

    widths = np.array([duty, 1 - duty]) / frequency
    lag = transition(delay)

    def interval(x, u, width):
        switch = lag @ (x + u * equilibrium) - u * equilibrium
        return transition(width - delay) @ (switch - u * equilibrium) + u * equilibrium

    offset = interval(interval(np.zeros(n), 1, widths[0]), -1, widths[1])
    start = np.linalg.solve(np.eye(n) - transition(1 / frequency), offset)
    threshold = c @ start
    plane = np.linalg.svd(c[None, :])[2][1:]

    def cycle(x):
        for width, u in zip(widths, (1, -1)):
            lo, hi = width * 0.99, width * 1.01
            for _ in range(45):
                mid = (lo + hi) / 2
                y = interval(x, u, mid)
                if u * (c @ y - threshold) < 0:
                    lo = mid
                else:
                    hi = mid
            np.testing.assert_allclose(c @ y, threshold, atol=1e-11)
            x = y
        return plane @ x

    eps = 1e-7
    jac = np.array([(cycle(start + eps * dx) - cycle(start - eps * dx)) / (2 * eps)
                    for dx in plane])
    return max(abs(np.linalg.eigvals(jac)))


class StabilityTests(unittest.TestCase):
    def test_competing_modes_and_reverse_crossing(self):
        circuit = reconstructed(NCORE)
        loop = fixture_loop(*circuit)
        self.assertEqual(len(loop.solve().branches), 3)
        low, reverse, high = loop.solve([.3, .5, .7], options=SolverOptions(harmonics=400)).branches
        for r, hz, radius in [(low, 25585, .17695), (reverse, 68210, 35.81925), (high, 496146, .92064)]:
            self.assertEqual(r.duty_range, (.3, .7))
            self.assertAlmostEqual(r.refined_frequency_hz[1], hz, delta=1)
            self.assertAlmostEqual(r.spectral_radius[1], radius, delta=1e-5)
            self.assertEqual(r.multipliers.shape, (3, 4))
            self.assertAlmostEqual(r.spectral_radius[0], r.spectral_radius[2], delta=1e-8)
            for i in (0, 1):
                measured = perturbed_radius(circuit, r.duties[i], r.refined_frequency_hz[i])
                self.assertAlmostEqual(r.spectral_radius[i], measured, delta=1e-4)
        np.testing.assert_array_equal(reverse.stability_status, StabilityStatus.UNSTABLE)
        self.assertTrue(np.isnan(reverse.decay_time_s).all())
        for r in (low, high):
            self.assertTrue(r.stable.all())
            np.testing.assert_allclose(r.spectral_radius ** (r.decay_time_s * r.refined_frequency_hz), 1 / np.e)

    def test_wider_range_reveals_unstable_endpoints(self):
        circuit = reconstructed(NCORE)
        loop = fixture_loop(*circuit)
        narrow = loop.characterize((.1, .9), target_frequency_hz=500e3)
        wide = loop.characterize(target_frequency_hz=500e3)
        self.assertTrue(narrow.converged and wide.converged and wide.full_duty_coverage)
        self.assertLess(narrow.max_spectral_radius, 1)
        self.assertGreater(wide.max_spectral_radius, 1)
        self.assertTrue(np.isnan(wide.max_decay_time_s))
        changes = np.flatnonzero(np.diff(wide.sweep.stable))
        self.assertEqual(changes.size, 2)
        self.assertTrue((np.diff(wide.sweep.duties)[changes] <= 1e-4).all())
        np.testing.assert_allclose(wide.sweep.duties[changes], [.0589, .9411], atol=1e-4)
        for j in (0, -1):
            sweep = wide.sweep
            self.assertEqual(sweep.stability_status[j], StabilityStatus.UNSTABLE)
            measured = perturbed_radius(circuit, sweep.duties[j], sweep.refined_frequency_hz[j])
            self.assertAlmostEqual(sweep.spectral_radius[j], measured, delta=1e-4)

    def test_stability_alone_can_reveal_a_narrow_unstable_interval(self):
        # A synthetic multiplier peaks halfway between otherwise sufficient duties.
        loop = fixture_loop(NUMERATOR, DENOMINATOR, DELAY)
        bounds = (.45, .55)
        center = .465625

        def peak(h):
            return .96 + .06 * np.exp(-((h - center) / .002) ** 2)

        baseline = loop.characterize(bounds, options=SolverOptions(stability=False))
        self.assertTrue((peak(baseline.sweep.duties) < 1).all())
        evaluated = []

        def analyze(modes, delay, h, f, codes, state, refined, eigen, radius, decay, points):
            evaluated.extend(h)
            radius[:] = peak(h)
            state[:] = np.where(radius < 1, StabilityStatus.STABLE, StabilityStatus.UNSTABLE)
            eigen[:, 0] = radius

        with patch("socd.sim._backends.cpu.scan._analyze", side_effect=analyze):
            result = loop.characterize(bounds)
        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.max_spectral_radius, 1.02)
        self.assertAlmostEqual(result.worst_duty["max_spectral_radius"], center)
        np.testing.assert_array_equal(sorted(evaluated), result.sweep.duties[result.sweep.duties <= .5])
        self.assertEqual(len(evaluated), result.diagnostics.evaluations)
        np.testing.assert_array_equal(result.sweep.spectral_radius, result.branches[0].spectral_radius)
        self.assertEqual(np.count_nonzero(np.diff(result.sweep.stable)), 4)

    def test_invalid_waveform_and_branch_birth(self):
        loop = fixture_loop(*reconstructed(NCORE))
        duties = [.1, .3, .5]
        reverse = loop.solve(duties, include_invalid=True).branches[1]
        np.testing.assert_array_equal(reverse.valid, [False, True, True])
        r = reverse
        self.assertEqual(r.stability_status[0], StabilityStatus.INVALID_WAVEFORM)
        self.assertTrue(np.isnan(r.spectral_radius[0]))
        valid = loop.solve(duties).branches
        self.assertEqual(valid[-1].duty_range, (.3, .5))
        self.assertTrue(all(b.valid.all() for b in valid))

    def test_idle_and_non_idle(self):
        for params, expected in [(AES_FIRST, .811565), (AES_SECOND, .840283)]:
            r = fixture_loop(*reconstructed(params)).solve()
            self.assertAlmostEqual(r.branches[0].spectral_radius.item(), expected, delta=1e-5)
        # A requested duty is searchable even if the band excludes the idle root.
        options = SolverOptions(frequency_range_hz=(2e5, 3e5))
        branch, = fixture_loop(NUMERATOR, DENOMINATOR, DELAY).solve(.1, options=options).branches
        self.assertAlmostEqual(branch.frequency_hz.item(), 233192, delta=5)
        self.assertTrue(branch.stable.item())

    def test_batch_landmarks_and_empty_scan(self):
        num, den = resonant_loop()
        args = ([np.zeros_like(num), num], den, DELAY)
        branches = fixture_loop(*args).solve(options=SolverOptions(frequency_points=48, harmonics=81)).branches
        self.assertEqual([b.loop_index for b in branches], [1, 1, 1])
        np.testing.assert_allclose([b.frequency_hz.item() for b in branches], [100123, 101363, 445006], atol=5)
        self.assertEqual([r.stable.item() for r in branches], [True, False, True])
        self.assertEqual(fixture_loop([0], [1]).solve().branches, [])
        result = fixture_loop(*args).solve(options=SolverOptions(frequency_rtol=1e-20))
        np.testing.assert_array_equal(result.status[:, 0], [SolveStatus.NO_BRACKET, SolveStatus.NOT_CONVERGED])

    def test_model_and_refinement_limits(self):
        for args, expected, harmonics in [
            (([1e6, -1], [0, 1], 0), StabilityStatus.UNRESOLVED, 400),
            ((NUMERATOR, DENOMINATOR, DELAY), StabilityStatus.UNRESOLVED, 1),
        ]:
            r, = fixture_loop(*args).solve(options=SolverOptions(harmonics=harmonics)).branches
            self.assertEqual(r.stability_status.item(), expected)
            self.assertTrue(np.isnan(r.spectral_radius.item()))
            self.assertFalse(r.stable.item())
        settings = SolverOptions(frequency_range_hz=(1e3, 2e6), harmonics=400)
        simple, delayed = fixture_loop([1], [1, 1e-5], 1e-6).solve(options=settings).branches
        self.assertEqual(delayed.stability_status.item(), StabilityStatus.UNSUPPORTED_DELAY)
        self.assertEqual(simple.multipliers.shape, (1, 0))
        self.assertEqual(simple.spectral_radius.item(), 0)

    def test_one_eigensolver_failure_is_local(self):
        eigvals = np.linalg.eigvals
        middle = None

        def fail_middle(matrix):
            nonlocal middle
            if matrix.ndim == 3:
                middle = matrix[1].copy()
                raise np.linalg.LinAlgError
            if np.array_equal(matrix, middle):
                raise np.linalg.LinAlgError
            return eigvals(matrix)

        with patch("numpy.linalg.eigvals", side_effect=fail_middle):
            run, = fixture_loop(NUMERATOR, DENOMINATOR, DELAY).solve([.3, .5, .7]).branches
        np.testing.assert_array_equal(run.stability_status, [
            StabilityStatus.STABLE, StabilityStatus.UNRESOLVED, StabilityStatus.STABLE,
        ])
        self.assertTrue(np.isnan(run.spectral_radius[1]))
        self.assertTrue(np.isnan(run.refined_frequency_hz[1]))

    def test_zero_delay(self):
        branch, = fixture_loop([1], [1, 6e-6, 11e-12, 6e-18]).solve().branches
        self.assertAlmostEqual(branch.spectral_radius.item(), .148734, delta=1e-5)
