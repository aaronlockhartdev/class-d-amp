"""Circuit and time-domain checks for Putzeys (AES 37th, 2009), Figs. 2 and 4."""

import unittest

import numpy as np
from numpy.polynomial import Polynomial
from reference_loops import fixture_loop

from socd.sim import SolverOptions

BAND = (1e3, 1e6)


def figure2(load_ohms):
    s = Polynomial([0, 1])
    # Y_feedback = 1/8k2 + 1/(680 + 1k + 1/(s*330p)) = y/a.
    a = 1 + s * 330e-12 * (680 + 1e3)
    y = a / 8.2e3 + s * 330e-12
    y_input = 1 / 1.8e3 + s * 2.2e-9
    z = y + a * y_input
    # Both feedback branches load the LC output node as well as setting Vcomp/Vout.
    numerator = z - (1 + s * 330e-12 * 1e3) * y_input
    denominator = z * (1 + s * 30e-6 * (1 / load_ohms + s * 680e-9)) + s * 30e-6 * y * y_input
    return numerator, denominator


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
        delays = [160e-9, 150e-9]
        batch = fixture_loop(num.coef, den.coef, delays)
        classical = batch.solve(options=SolverOptions(frequency_range_hz=BAND, harmonics=1))
        harmonic = batch.solve(options=SolverOptions(frequency_range_hz=BAND, harmonics=400))
        for result, expected in [(classical, [475922, 494085]), (harmonic, [449370, 466264])]:
            np.testing.assert_allclose([b.frequency_hz.item() for b in result.branches], expected, atol=2, rtol=0)

    def test_figure2_harmonics_match_time_domain(self):
        duties = [0.1, 0.3, 0.499, 0.5, 0.501, 0.7, 0.9]
        for load, idle_gain in [(4, 318), (3, 347)]:
            num, den = figure2(load)
            for delay in [160e-9, 150e-9]:
                with self.subTest(load=load, delay=delay):
                    result = fixture_loop(num.coef, den.coef, delay).solve(
                        duties, options=SolverOptions(frequency_range_hz=BAND, harmonics=600),
                    ).branches[0]
                    for duty, f, dc in zip(duties, result.frequency_hz, result.dc_input):
                        # Edge equality and sampled comparator polarity between edges (Fig. 6).
                        phase = np.r_[0, duty, np.linspace(0.001, duty - 0.001, 64),
                                      np.linspace(duty + 0.001, 0.999, 64)]
                        rise, fall, *between = periodic_voltage(num, den, delay, f, duty, phase)
                        self.assertAlmostEqual(rise, fall, delta=1e-8)
                        self.assertTrue(np.all(np.asarray(between[:64]) > rise))
                        self.assertTrue(np.all(np.asarray(between[64:]) < rise))
                        mean = -(2 * duty - 1) * num(0) / den(0)
                        self.assertAlmostEqual(dc, mean - rise, delta=1e-8)
                    if delay == 150e-9:
                        # Approximate idle gains read from Fig. 12, with 3 Ω above 4 Ω.
                        self.assertAlmostEqual(result.dc_gain[3], idle_gain, delta=3)

    def test_figure4_left_limit(self):
        duties = np.array([0.1, 0.2, 0.5, 0.8, 0.9])
        # H(s) = 1 - 1e6/s after accounting for the simulator's inversion.
        # The ideal integrator ramps between thresholds so f = 1e6*h*(1-h).
        result = fixture_loop([1e6, -1], [0, 1]).solve(duties, options=SolverOptions(harmonics=3000)).branches[0]
        np.testing.assert_allclose(result.frequency_hz, 1e6 * duties * (1 - duties), atol=40, rtol=0)
        np.testing.assert_allclose(result.dc_input, 2 * duties - 1, atol=1e-10, rtol=0)
        np.testing.assert_allclose(result.dc_gain, 1, atol=1e-9, rtol=0)
