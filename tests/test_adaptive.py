"""Resolution tests, including a deliberately narrow competing oscillation mode."""

import unittest

import numpy as np
from test_simulator import DELAY, DENOMINATOR, LOOP, NUMERATOR

from experiments.reference_loops import fixture_loop
from socd.sim import SolverOptions, SolveStatus
from socd.sim._backends.cpu.frequency import _estimated_margin
from socd.sim._backends.cpu.scan import _landmarks

BAND = (1e3, 1e6)


def resonant_loop():
    # Synthetic sixth-order stress case, not a published amplifier design.
    # Add a 100 kHz biquad with pole Q=500 and zero Q=30 to the historical LC loop.
    w = 2 * np.pi * 100_000
    num = np.convolve(NUMERATOR, [1, 1 / (30 * w), 1 / w**2])
    den = np.convolve(DENOMINATOR, [1, 1 / (500 * w), 1 / w**2])
    return num, den


class AdaptiveTests(unittest.TestCase):
    def test_narrow_competing_mode(self):
        loop = fixture_loop(*resonant_loop(), DELAY)
        for points in (48, 95, 5000):
            result = loop.solve(options=SolverOptions(frequency_points=points, harmonics=81))
            self.assertEqual(len(result.branches), 3)
        result = loop.characterize((.3, .7), options=SolverOptions(frequency_points=48, harmonics=40))
        self.assertEqual(result.sweep.status[np.searchsorted(result.sweep.duties, .5)], SolveStatus.AMBIGUOUS)
        self.assertFalse(result.full_duty_coverage)
        for target, expected in [(100e3, 100123), (445e3, 445006)]:
            r = loop.characterize((.3, .7), mode="screen", target_frequency_hz=target)
            self.assertAlmostEqual(r.idle_frequency_hz, expected, delta=2)

    def test_narrow_notch_disqualifies_apparent_single_crossover(self):
        w = 2 * np.pi * 18_000
        num = [1., 1 / (500 * w), 1 / w**2]
        den = np.convolve([1., 1 / (25 * w), 1 / w**2], [1., 1 / (2 * np.pi * 10_000)])
        # The low-pass crosses near 39 kHz, but the notch also crosses twice at 18 kHz.
        num, den = (x[0] for x in fixture_loop(num, den)._circuits[:2])
        features = _landmarks(num, den, 0., 100_000)
        self.assertTrue(np.isnan(_estimated_margin(num, den, 0., 4., 100_000, features)).all())

    def test_gain_can_fail_convergence_even_when_frequency_agrees(self):
        result = LOOP.characterize((.1, .5), options=SolverOptions(frequency_points=100, harmonics=100))
        self.assertLess(result.diagnostics.frequency_change_hz[0], 1e-4 * result.sweep.frequency_hz[0])
        self.assertGreater(result.diagnostics.dc_gain_change[0], 1e-3 * result.sweep.dc_gain[0])
        self.assertFalse(result.converged)

    def test_local_gain_against_independent_duty_perturbation(self):
        result = LOOP.characterize((.1, .5), options=SolverOptions(frequency_points=100, harmonics=300))
        self.assertTrue(result.full_duty_coverage)
        self.assertTrue(result.converged)
        step = 1e-4
        other = LOOP.solve([.1 - step, .1 + step], options=SolverOptions(frequency_points=100, harmonics=601)).branches[0]
        gain = 4 * step / np.diff(other.dc_input).item()
        self.assertAlmostEqual(result.sweep.dc_gain[0], gain, delta=0.02)
        self.assertAlmostEqual(result.dc_gain_ripple_db, 1.969, delta=0.005)
        self.assertAlmostEqual(result.min_audio_loop_gain_db, 31.12, delta=0.01)

    def test_batch_corners_have_separate_budgets_and_weighted_fits(self):
        batch = fixture_loop([NUMERATOR, [0, 0, 0]], DENOMINATOR, DELAY)
        result = batch.characterize((.1, .5), options=SolverOptions(frequency_points=100, harmonics=300))
        np.testing.assert_array_equal(result.full_duty_coverage, [True, False])
        counts = result.diagnostics.evaluations
        self.assertGreater(counts[0], counts[1])
        self.assertTrue(np.isnan(result.sweep.duties[1, counts[1]:]).all())
        h = np.linspace(.1, .5, 201)
        v = LOOP.solve(h, options=SolverOptions(stability=False)).branches[0].dc_input
        fit = np.polyval(np.polyfit(h, v, 1), h)
        self.assertAlmostEqual(result.peak_dc_nonlinearity[0], max(abs(v - fit)), delta=6e-7)

    def test_budget_exhaustion_is_not_success(self):
        result = LOOP.characterize((.1, .5), max_evaluations=18)
        self.assertEqual(result.diagnostics.evaluations, 18)
        self.assertFalse(result.diagnostics.refinement_complete)
        self.assertFalse(result.full_duty_coverage)
        self.assertFalse(result.converged)
        with self.assertRaises(ValueError):
            LOOP.characterize(max_evaluations=2)
