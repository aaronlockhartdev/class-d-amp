import unittest

import numpy as np
from test_simulator import DELAY, DENOMINATOR, LOOP, NUMERATOR

from experiments.reference_loops import NCORE, fixture_loop, reconstructed
from socd.sim import SolverOptions, SolveStatus, StabilityStatus
from socd.sim._backends.cpu.frequency import _estimated_margin


class CharacterizationTests(unittest.TestCase):
    def test_valid_and_failed_corners(self):
        batch = fixture_loop([NUMERATOR, [0, 0, 0]], DENOMINATOR, DELAY)
        r = batch.characterize((.1, .5), mode="screen")
        np.testing.assert_array_equal(r.full_duty_coverage, [True, False])
        np.testing.assert_array_equal(r.converged, [True, False])
        self.assertAlmostEqual(r.idle_frequency_hz[0], 449239, delta=2)
        self.assertTrue(np.isnan(r.idle_frequency_hz[1]))
        self.assertGreater(r.min_edge_slope[0], 0)
        self.assertGreater(r.min_threshold_clearance[0], 0)
        self.assertAlmostEqual(r.dc_gain_ripple_db[0], 1.97, delta=.02)
        self.assertAlmostEqual(r.min_audio_loop_gain_db[0], 31.12, delta=.03)
        self.assertTrue(np.isnan(r.diagnostics.estimated_phase_margin_rad).all())

    def test_full_requested_interval_and_locations(self):
        r = LOOP.characterize()
        self.assertEqual(r.sweep.duty_range, (.05, .95))
        self.assertTrue(r.converged and r.full_duty_coverage)
        self.assertEqual(np.count_nonzero(r.sweep.duties == .5), 1)
        self.assertEqual(r.sweep.duties.size, 2 * r.diagnostics.evaluations - 1)
        np.testing.assert_array_equal(r.sweep.dc_input, -r.sweep.dc_input[::-1])
        np.testing.assert_array_equal(r.sweep.multipliers, r.sweep.multipliers[::-1])
        self.assertTrue(np.all(np.diff(r.sweep.duties) > 0))
        self.assertEqual(r.worst_duty['max_spectral_radius'], .5)
        self.assertAlmostEqual(r.max_spectral_radius, np.max(r.sweep.spectral_radius))
        self.assertAlmostEqual(r.max_decay_time_s, np.max(r.sweep.decay_time_s))
        self.assertTrue(np.isfinite(r.min_audio_loop_gain_frequency_hz))
        self.assertEqual(r.worst_duty["min_dc_gain"], .05)
        self.assertEqual(r.worst_duty["min_audio_loop_gain_db"], .05)
        r = LOOP.characterize((.1, .3), options=SolverOptions(stability=False))
        self.assertEqual(r.sweep.duty_range, (.1, .3))
        self.assertLess(r.max_frequency_hz, r.idle_frequency_hz)
        self.assertAlmostEqual(r.max_frequency_hz, 404756, delta=2)
        self.assertTrue(np.isnan(r.max_spectral_radius))
        np.testing.assert_array_equal(r.sweep.stability_status, StabilityStatus.SKIPPED)

    def test_explicit_limits_are_sampled(self):
        limits = [.113, .871]
        for mode in ("screen", "adaptive"):
            h = LOOP.characterize(include_duties=limits, mode=mode).sweep.duties
            self.assertTrue(np.all(np.isin(limits, h)))
            self.assertTrue(np.all(np.diff(h) > 0))
        with self.assertRaises(ValueError):
            LOOP.characterize(include_duties=[.049])

    def test_target_selects_only_at_idle(self):
        loop = fixture_loop(*reconstructed(NCORE))
        r = loop.characterize((.1, .9), target_frequency_hz=500e3, mode='screen')
        self.assertTrue(r.full_duty_coverage)
        self.assertAlmostEqual(r.idle_frequency_hz, 496146, delta=2)
        self.assertAlmostEqual(r.min_frequency_hz, 242669, delta=2)
        self.assertEqual(len(r.branches), 3)
        self.assertIs(r.branches, r.branches)
        reverse = loop.characterize((.1, .5), mode="screen", target_frequency_hz=68e3).sweep
        self.assertNotEqual(reverse.status[0], SolveStatus.OK)
        self.assertEqual(reverse.stability_status[-1], StabilityStatus.UNSTABLE)
        self.assertAlmostEqual(reverse.frequency_hz[-1], 68210, delta=2)

    def test_underresolved_idle(self):
        result = LOOP.characterize((.3, .7), mode='screen', options=SolverOptions(harmonics=1))
        self.assertFalse(result.converged)
        self.assertTrue(np.any(result.diagnostics.frequency_change_hz > 1e3))

    def test_surrogate_margin_against_single_pole_with_delay(self):
        pole = 2 * np.pi * 2000
        delay, gain = 10e-6, 2.
        expected_f = pole * np.sqrt(gain**2 - 1) / (2 * np.pi)
        expected_margin = np.pi - np.arccos(1 / gain) - 2 * np.pi * expected_f * delay
        f, margin = _estimated_margin(np.array([pole]), np.array([-pole, 1.]), delay, gain, 10_000.)
        self.assertAlmostEqual(f, expected_f, places=7)
        self.assertAlmostEqual(margin, expected_margin, places=10)
        self.assertTrue(np.isnan(_estimated_margin(np.array([pole]), np.array([-pole, 1.]), delay, gain, 2000.)).all())
