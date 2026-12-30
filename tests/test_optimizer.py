import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from experiments.pilot import PILOT
from socd.opt import DEFAULT_OPTIONS, Plant, Problem, Requirements, Space
from socd.opt.verify import switching
from socd.sim import Amplifier, Loop


class SearchSpaceTests(unittest.TestCase):
    def test_paired_nets_and_physical_feedback(self):
        f = np.geomspace(20., 1e7, 100)
        s = 2j*np.pi*f
        for order in range(3, 13):
            voltage, mixed = Space(order), Space(order, "mixed")
            x = mixed.sobol(2, 229)
            np.testing.assert_array_equal(voltage.sobol(2, 229), x[:, :-2])
            np.testing.assert_array_equal(mixed.sobol(1, 229), x[:2])
            for plant in (Plant(), Plant(load_ohm=8.)):
                loop = voltage.decode(x[:, :-2], plant)
                self.assertEqual(loop.poles.shape, (4, order))
                self.assertTrue((loop.poles.real < 0).all())
                np.testing.assert_allclose(loop.response(0.), 1., rtol=1e-12)
                # i_L/v_C = Y_load, u/v_C = 1 + s L Y_load, independent of controller.
                y = s*plant.capacitance_f + 1/plant.load_ohm
                ratio = (1 + .015*(2*x[:, -2:-1]-1)*y
                         + .00025*(2*x[:, -1:]-1)*(1 + s*plant.inductance_h*y))
                np.testing.assert_allclose(mixed.decode(x, plant).response(f),
                                           loop.response(f)*ratio, rtol=1e-9)

    def test_switching_realization_matches_screened_feedback(self):
        f = np.geomspace(20., 1e7, 100)
        plant = Plant(3., 27e-6, 714e-9, 157.5e-9)
        for order in (3, 5, 10, 12):
            for family in ("voltage", "mixed"):
                space = Space(order, family)
                x = space.sobol(1, 229)[0]
                amp = space.amplifier(x, plant)
                expected = space.decode([x], plant).response(f)[0]
                np.testing.assert_allclose(amp.loop.response(f), expected, rtol=1e-7)

    def test_voltage_error_only_drives_controller_states(self):
        plant = Plant(8., parallel_rc=(24., 1e-6))
        for feedback in ("voltage", "mixed"):
            space = Space(6, feedback)
            direct = replace(space, reference="comparator")
            x = space.sobol(1, 229)[0]
            a, b = (s.amplifier(x, plant) for s in (space, direct))
            np.testing.assert_array_equal(a.loop.poles, b.loop.poles)
            m = a._systems[0]
            expected = np.zeros_like(m.b)
            expected[2:6] = -m.a[2:6, 1]/m.scale[1]
            np.testing.assert_allclose(m.input_b, expected)
            self.assertNotEqual(m.input_b[2], 0.)
            self.assertAlmostEqual(m.input_d, -m.c[1]/m.scale[1])
            self.assertEqual(b._systems[0].input_d, -1.)

    def test_pilot_switching_and_recovery_are_separate(self):
        space = Space(10)
        row = switching(space, PILOT, Plant(), Requirements())
        self.assertEqual(row["status"], "ok")
        self.assertLess(row["carrier_error"], 1e-5)
        self.assertAlmostEqual(row["thd_db"], -135.56, delta=.05)
        self.assertAlmostEqual(row["imd_db"], -137.14, delta=.05)
        self.assertEqual(row["startup"], "recovered")
        self.assertEqual(row["clip_positive"], "timeout")
        self.assertEqual(row["clip_negative"], "timeout")

        with patch.object(Amplifier, "recovery", side_effect=ValueError("capture failed")):
            failed = switching(space, PILOT, Plant(), Requirements())
        self.assertEqual(failed["clip_negative"], "unresolved: capture failed")
        for key in ("status", "thd_db", "imd_db"):
            self.assertEqual(failed[key], row[key])

    def test_structure_and_coordinate_checks(self):
        for order in (2, 13):
            with self.assertRaises(ValueError):
                Space(order)
        with self.assertRaises(ValueError):
            Space(5, "unknown")
        with self.assertRaises(ValueError):
            Space(5, reference="unknown")
        for x in ([], [.5, .5], [[0., 1., 2.]], [[0., 1.1]], [[np.nan, .5]], [[.5, 1j]]):
            with self.assertRaises(ValueError):
                Space(3).decode(x)
        for plant in ({"load_ohm": 0}, {"delay_s": -1.}, {"capacitance_f": np.inf}):
            with self.assertRaises(ValueError):
                Plant(**plant)
        with self.assertRaises(ValueError):
            Problem(Space(3)).evaluate([[.5, .5]], options=replace(DEFAULT_OPTIONS, stability=False))

    def test_single_batched_call_and_feasibility(self):
        points = [[.5, .5], [1., 0.], [0., 1.], [.3, .9]]
        with patch.object(Loop, "characterize", autospec=True, side_effect=Loop.characterize) as scan:
            result = Problem(Space(3)).evaluate(points)
            scan.assert_called_once()
        np.testing.assert_array_equal(result.feasible, [True, False, False, False])
        self.assertTrue(result.constraints["unconverged"][1])
        self.assertFalse(result.constraints["unstable"][1])
        self.assertGreater(result.constraints["idle_high"][1], 0.)
        self.assertGreater(result.constraints["idle_low"][3], 0.)
        self.assertAlmostEqual(result.diagnostics["idle_hz"][0], 517609., delta=1.)
        self.assertAlmostEqual(result.objectives["thd_db"][0], -83.315, delta=.02)
        self.assertAlmostEqual(result.objectives["imd_db"][0], -90.548, delta=.02)
        self.assertGreater(result.objectives["audio_gain_db"][0], 30.)

    def test_normal_gain_objectives_reuse_wide_scan(self):
        space = Space(5)
        x = space.sobol(7, 229)[[10]]
        result = Problem(space).evaluate(x)
        sweep = space.decode(x).characterize((.05, .95), include_duties=[.1, .9], target_frequency_hz=5e5,
                                             options=DEFAULT_OPTIONS, mode="screen").sweep
        gain = sweep.dc_gain[(sweep.duties >= .1) & (sweep.duties <= .9)]
        d = result.diagnostics
        self.assertAlmostEqual(result.objectives["gain_ripple_db"].item(), 20*np.log10(gain.max()/gain.min()))
        self.assertLess(result.objectives["gain_ripple_db"].item(), d["full_gain_ripple_db"].item())
        expected = d["min_full_audio_gain_db"].item() + 20*np.log10(gain.min()/sweep.dc_gain.min())
        self.assertAlmostEqual(result.objectives["audio_gain_db"].item(), expected)

    def test_outer_instability_is_an_objective_not_a_veto(self):
        space = Space(5)
        points = space.sobol(7, 229)[10:11]
        result = Problem(space).evaluate(points)
        d = result.diagnostics
        self.assertTrue(result.feasible.item())
        self.assertGreater(d["max_radius"].item(), 1.)
        self.assertLess(d["normal_max_radius"].item(), 1.)
        self.assertTrue(.05 < d["first_instability_duty"].item() < .1)
        depth = d["stable_modulation"].item()
        self.assertTrue(.8 <= depth < .9)
        self.assertEqual(result.objectives["stable_modulation"].item(), depth)
        self.assertAlmostEqual(d["stable_power_fraction"].item(), depth**2)
        strict = Problem(space, requirements=Requirements(stability_duty_range=(.05, .95))).evaluate(points)
        self.assertTrue(strict.constraints["unstable"].item())
        self.assertFalse(strict.feasible.item())
        corners = Problem(space, plants=(Plant(), Plant(5.))).evaluate(points)
        self.assertTrue(corners.feasible.item())
        self.assertGreater(corners.diagnostics["first_instability_duty"].item(), d["first_instability_duty"].item())
        self.assertAlmostEqual(corners.diagnostics["stable_modulation"].item(), .8)
        self.assertAlmostEqual(corners.diagnostics["stable_power_fraction"].item(), .64)

    def test_stricter_limits_are_not_misclassified_as_instability(self):
        req = Requirements(max_spectral_radius=.2, idle_frequency_range_hz=(520e3, 580e3),
                           switching_frequency_range_hz=(200e3, 600e3), min_threshold_clearance=.001)
        result = Problem(Space(3), requirements=req).evaluate([[.5, .5]])
        self.assertTrue(result.stable.item())
        self.assertFalse(result.feasible.item())
        for key in ("radius_excess", "idle_low", "switching_low", "bad_crossing"):
            self.assertGreater(result.constraints[key].item(), 0)
        self.assertTrue(np.isnan(result.diagnostics["first_instability_duty"].item()))
        self.assertAlmostEqual(result.diagnostics["stable_power_fraction"].item(), .81)

    def test_modulation_sets_symmetric_stability_with_room_for_characterization(self):
        limits = Requirements()
        self.assertEqual(limits.with_modulation(.8), limits)
        self.assertEqual(limits.with_modulation(.84).stability_duty_range, (.08, .92))
        self.assertEqual(limits.with_modulation(.84).characterization_duty_range, (.05, .95))
        self.assertEqual(limits.with_modulation(.95).characterization_duty_range, (.025, .975))
        for invalid in [None, True, 0, -1, 1, np.nan, "80", [.84]]:
            with self.assertRaisesRegex(ValueError, "modulation depth"):
                limits.with_modulation(invalid)

    def test_requirements_validation(self):
        for kwargs in ({"max_spectral_radius": 1.1}, {"max_spectral_radius": 0.},
                       {"stability_duty_range": (.01, .99)}, {"stability_duty_range": (.5, .9)},
                       {"idle_frequency_range_hz": (5e5, 4e5)}, {"target_frequency_hz": 1e6},
                       {"switching_frequency_range_hz": (1e4, 3e5)}, {"min_edge_slope": np.nan},
                       {"audio_band_hz": (20., np.inf)}, {"min_threshold_clearance": -1.}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Requirements(**kwargs)

    def test_inconclusive_screen_is_retryable(self):
        space = Space(3, "mixed")
        points = [[.5912337, .1810991, .41938087, .09543416]]
        first = Problem(space).evaluate(points)
        self.assertTrue(first.retry.item())
        self.assertFalse(first.feasible.item())
        fine = Problem(space).evaluate(points, options=replace(DEFAULT_OPTIONS, harmonics=1500))
        self.assertTrue(fine.feasible.item())
        self.assertFalse(fine.retry.item())

    def test_competing_attractor_is_not_a_penalty(self):
        result = Problem(Space(5)).evaluate([[.743392, .795902, .418744, .552360, .940597, .948346]])
        self.assertTrue(result.diagnostics["stable_competitor"].item())
        self.assertTrue(result.feasible.item())

    def test_corner_reduction_preserves_failures_and_worst_objective(self):
        points = [[.5, .5], [.1, .2]]
        space = Space(3)
        plants = (Plant(8.), Plant(3.))
        a, b = [Problem(space, plants=(p,)).evaluate(points) for p in plants]
        both = Problem(space, plants=plants).evaluate(points)
        np.testing.assert_array_equal(a.feasible, [True, True])
        np.testing.assert_array_equal(both.feasible, [True, False])
        for key in a.objectives:
            worst = np.minimum if key in ("audio_gain_db", "stable_modulation") else np.maximum
            np.testing.assert_allclose(both.objectives[key], worst(a.objectives[key], b.objectives[key]))
        np.testing.assert_allclose(both.objectives["idle_spread_hz"],
                                   abs(a.diagnostics["idle_hz"] - b.diagnostics["idle_hz"]))
