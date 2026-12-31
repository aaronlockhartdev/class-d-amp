import unittest

import numpy as np
from reference_loops import AES_FIRST, AES_SECOND, NCORE, fixture_loop, reconstructed
from scipy.linalg import expm

from socd.sim import Analytic, Switching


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
    jac = np.array([(cycle(start + eps * dx) - cycle(start - eps * dx)) / (2 * eps) for dx in plane])
    return max(abs(np.linalg.eigvals(jac)))


class StabilityTests(unittest.TestCase):
    def test_modes_and_independent_return_map(self):
        circuit = reconstructed(NCORE)
        loop = fixture_loop(*circuit)
        low, reverse, high = Analytic().solve(loop)
        for r, hz, radius in [(low, 25585, 0.17695), (reverse, 68210, 35.81925), (high, 496146, 0.92064)]:
            self.assertAlmostEqual(r.frequency_hz, hz, delta=1)
            self.assertAlmostEqual(r.spectral_radius, radius, delta=1e-5)
            self.assertEqual(r.multipliers.shape, (4,))
        self.assertEqual([low.stable, reverse.stable, high.stable], [True, False, True])
        for points in Analytic().solve(loop, [0.3, 0.5]):
            self.assertEqual(len(points), 3)
            for point in points:
                radius = perturbed_radius(circuit, point.duty, point.frequency_hz)
                self.assertAlmostEqual(point.spectral_radius, radius, delta=1e-4)
                trace = Switching().run(loop, 3.4 / point.frequency_hz, initial=point)
                self.assertEqual(trace.duty.size, 3)
                np.testing.assert_allclose(trace.duty, point.duty, atol=1e-7)

    def test_waveform_rejection_and_unstable_endpoints(self):
        loop = fixture_loop(*reconstructed(NCORE))
        a, b, c = Analytic().solve(loop, [0.05, 0.1, 0.95])
        self.assertEqual(len(b), 2)
        self.assertTrue(b[-1].stable)
        self.assertFalse(a[-1].stable)
        self.assertAlmostEqual(a[-1].spectral_radius, c[-1].spectral_radius)
        self.assertAlmostEqual(a[-1].dc_input, -c[-1].dc_input)
        self.assertAlmostEqual(a[-1].dc_gain, c[-1].dc_gain, delta=1e-6)

    def test_stability_optional(self):
        for params, expected in [(AES_FIRST, 0.811565), (AES_SECOND, 0.840283)]:
            loop = fixture_loop(*reconstructed(params))
            (r,) = Analytic().solve(loop)
            self.assertAlmostEqual(r.spectral_radius, expected, delta=1e-5)
            (fast,) = Analytic(stability=False).solve(loop)
            self.assertEqual(fast.frequency_hz, r.frequency_hz)
            self.assertIsNone(fast.stable)
            self.assertIsNone(fast.multipliers)

    def test_zero_delay(self):
        loop = fixture_loop([1], [1, 6e-6, 11e-12, 6e-18])
        (point,) = Analytic().solve(loop)
        self.assertAlmostEqual(point.spectral_radius, 0.148734, delta=1e-5)
        trace = Switching().run(loop, 1e-4, initial=point)
        np.testing.assert_allclose(trace.frequency_hz, point.frequency_hz)
