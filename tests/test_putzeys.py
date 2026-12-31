"""Circuit and time-domain checks for Putzeys (AES 37th, 2009), Figs. 2 and 4."""

import unittest

import numpy as np
from reference_loops import AES_FIRST, AES_SECOND, figure2, fixture_loop, reconstructed
from scipy.optimize import brentq

from socd.sim import Analytic, Loop, Switching, harmonic_error


def periodic_voltage(num, den, delay, frequency, duty, phase):
    """Periodic step response for a strictly proper loop with distinct, stable poles."""
    poles = den.roots()
    residues = -num(poles) / den.deriv()(poles)  # Include the comparator inversion.
    high, low = duty / frequency, (1 - duty) / frequency
    rise = (np.exp(poles * low) * np.expm1(poles * high) - np.expm1(poles * low)) / (
        -poles * np.expm1(poles / frequency)
    )
    fall = np.exp(poles * high) * rise + np.expm1(poles * high) / poles
    t = np.remainder(phase / frequency - delay, 1 / frequency)[:, None]
    during_high = np.exp(poles * t) * rise + np.expm1(poles * t) / poles
    during_low = np.exp(poles * (t - high)) * fall - np.expm1(poles * (t - high)) / poles
    return np.sum(np.where(t < high, during_high, during_low) * residues, axis=1).real


class PutzeysTests(unittest.TestCase):
    def test_figure2_idle_and_delay_discrepancy(self):
        num, den = figure2(4)
        for delay, classical, exact in [(160e-9, 475922, 449370), (150e-9, 494085, 466264)]:
            loop = fixture_loop(num.coef, den.coef, delay)
            phase = brentq(lambda f, loop=loop: harmonic_error(loop, f, harmonics=1), 400e3, 550e3)
            self.assertAlmostEqual(phase, classical, delta=2.0)
            (idle,) = Analytic().solve(loop)
            self.assertAlmostEqual(idle.frequency_hz, exact, delta=1.0)
            self.assertAlmostEqual(harmonic_error(loop, idle.frequency_hz), 0.0, delta=1e-8)
            self.assertTrue(idle.stable)

    def test_figure2_harmonics_match_time_domain(self):
        duties = [0.1, 0.3, 0.499, 0.5, 0.501, 0.7, 0.9]
        for load, idle_gain in [(4, 318), (3, 347)]:
            num, den = figure2(load)
            for delay in [160e-9, 150e-9]:
                with self.subTest(load=load, delay=delay):
                    loop = fixture_loop(num.coef, den.coef, delay)
                    result = Analytic().solve(loop, duties)
                    for (point,) in result:
                        duty, f, dc = point.duty, point.frequency_hz, point.dc_input
                        # Edge equality and sampled comparator polarity between edges (Fig. 6).
                        phase = np.r_[
                            0,
                            duty,
                            np.linspace(0.001, duty - 0.001, 64),
                            np.linspace(duty + 0.001, 0.999, 64),
                        ]
                        rise, fall, *between = periodic_voltage(num, den, delay, f, duty, phase)
                        self.assertAlmostEqual(rise, fall, delta=1e-12)
                        self.assertTrue(np.all(np.asarray(between[:64]) > rise))
                        self.assertTrue(np.all(np.asarray(between[64:]) < rise))
                        mean = -(2 * duty - 1) * num(0) / den(0)
                        self.assertAlmostEqual(dc, mean - rise, delta=1e-12)
                    if delay == 150e-9:
                        # Approximate idle gains read from Fig. 12, with 3 Ω above 4 Ω.
                        self.assertAlmostEqual(result[3][0].dc_gain, idle_gain, delta=3)

    def test_aes_held_out_modulator_gain(self):
        # Positive halves of Figs. 16 and 20. Neither axis is duty cycle.
        x = [0.1, 0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.92]
        first = [
            1.002,
            1.002,
            1.002,
            0.994,
            0.979,
            0.961,
            0.935,
            0.895,
            0.841,
            0.775,
            0.687,
            0.607,
            0.521,
            0.485,
        ]
        second = [
            1.002,
            1.006,
            1.013,
            1.023,
            1.034,
            1.034,
            1.031,
            1.019,
            0.987,
            0.927,
            0.832,
            0.712,
            0.586,
            0.536,
        ]
        for params, target in [(AES_FIRST, first), (AES_SECOND, second)]:
            loop = fixture_loop(*reconstructed(params))
            rows = Analytic(stability=False).solve(loop, np.linspace(0.5, 0.96, 231))
            gain = np.array([p.dc_gain for (p,) in rows])
            normalized_input = np.array([p.dc_input for (p,) in rows]) * gain[0]
            self.assertTrue(np.all(np.diff(normalized_input) > 0))
            self.assertGreater(normalized_input[-1], x[-1])
            predicted = np.interp(x, normalized_input, gain / gain[0])
            np.testing.assert_allclose(predicted, target, rtol=0, atol=0.025)

    def test_figure4_left_limit_and_bias(self):
        # H(s) = 1 - 1e6/s. Moving a threshold alone cannot cancel mean integrator drive.
        loop = fixture_loop([1e6, -1], [0, 1])
        driven = Loop.from_ports([[0]], [[1e6, -1e6]], [[1], [0]], [[-1, 0], [1, 0]])
        for h in (0.1, 0.2, 0.5, 0.8, 0.9):
            (point,) = Analytic().solve(loop, h)
            self.assertAlmostEqual(point.frequency_hz, 1e6 * h * (1 - h), delta=1e-6)
            self.assertAlmostEqual(point.dc_input, 2 * h - 1)
            self.assertAlmostEqual(point.dc_gain, 1.0)
            self.assertEqual(point.state is None, h != 0.5)
            if h != 0.5:
                with self.assertRaises(ValueError):
                    Switching().run(loop, 0.001, initial=point)
            (cycle,) = Analytic().solve(driven, h)
            self.assertAlmostEqual(cycle.state.drive, 2 * h - 1)
            trace = Switching().run(driven, 0.0001, initial=cycle)
            self.assertGreater(trace.duty.size, 3)
            np.testing.assert_allclose(trace.duty, h)
            np.testing.assert_allclose(trace.frequency_hz, point.frequency_hz)
        truncated = brentq(lambda f: harmonic_error(loop, f, harmonics=3000), 200e3, 300e3)
        self.assertAlmostEqual(truncated, 249966, delta=1.0)
