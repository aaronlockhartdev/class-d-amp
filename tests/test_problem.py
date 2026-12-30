import csv
import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from socd.opt import (
    Architecture,
    ComplexPolePair,
    ComplexZeroPair,
    Controller,
    Measurements,
    Objective,
    Plant,
    Problem,
    Range,
    RealPole,
    RealZero,
    Requirements,
    Space,
)
from socd.opt.verify import switching
from socd.sim import Loop


class ControllerTests(unittest.TestCase):
    def test_delay_coordinate_round_trip_and_corner_scaling(self):
        from socd.opt.study import _problem, problem_spec

        nominal = Plant(delay_s=100e-9)
        for controller in (Space(3), Space(4, 'mixed'), Architecture('v-r-r+i-r-r')):
            fixed = Problem(controller, plants=(nominal, Plant(8, delay_s=103e-9)))
            problem = fixed.with_delay()
            self.assertEqual(_problem(problem_spec(problem)), problem)
            self.assertEqual(_problem(problem_spec(fixed)), fixed)
            self.assertEqual(problem.space.dimension, controller.dimension+1)
            points = problem.space.sobol(1, 229)
            points[:, -1] = [0., .25]
            delays = problem.space.values(points)['delay_s']
            self.assertEqual(delays[0], 50e-9)
            self.assertEqual([p.load_ohm for p in problem.plants], [4, 8, 4, 4, None, None])
            for p, ratio in zip(problem.plants, (1, 1.03, .95, 1.05, 1, 1.05), strict=True):
                loop = problem.space.decode(points, p)
                np.testing.assert_allclose(loop.delay, delays*ratio, atol=0.)
                model, failed = problem.space.screen_batch(points, p)
                np.testing.assert_allclose(model._circuits[2], loop.delay, atol=0.)
                if failed is not None:
                    self.assertFalse(failed.any())
                amp = problem.space.amplifier(points[0], p)
                self.assertEqual(amp.loop.delay, loop.delay[0])
        for floor in (0, -1, True, np.inf, np.nan, 2e-6):
            with self.assertRaises(ValueError):
                fixed.with_delay(floor)
        with self.assertRaises(ValueError):
            Problem(Space(3), plants=(Plant(delay_s=0),)).with_delay()

    def test_duplicate_points_and_plants_scanned_once(self):
        spec = Problem(Space(3), plants=(Plant(), Plant(), Plant(8)))
        points = spec.space.sobol(1, 229)
        with patch.object(Space, 'screen_batch', autospec=True, side_effect=Space.screen_batch) as scan:
            result = spec.evaluate(points[[1, 0, 1]])
        self.assertEqual([len(c.args[1]) for c in scan.call_args_list], [2, 2])
        expected = replace(spec, plants=(Plant(), Plant(8))).evaluate(points)
        for group in ('objectives', 'diagnostics', 'constraints'):
            for name, values in getattr(expected, group).items():
                np.testing.assert_allclose(getattr(result, group)[name], values[[1, 0, 1]])

    def test_three_spellings_share_one_decoder(self):
        short = Architecture("v-ir-rr+i-c-r")
        words = Architecture("voltage: poles=origin,real zeros=real,real + current: zeros=real poles=pair")
        self.assertEqual(words, short)
        typed = Architecture.from_paths(
            Controller(poles=[RealPole(0), RealPole(Range(1e3, 4e6))],
                       zeros=[RealZero(Range(1e3, 4e6)), RealZero(Range(1e3, 4e6))]),
            Controller(sensor="current", poles=[ComplexPolePair(Range(1e3, 4e6), Range(.51, 16))],
                       zeros=[RealZero(Range(1e3, 4e6))], gain=Range(-.1, .1)),
        )
        self.assertEqual(short.describe(), typed.describe())
        self.assertIn("reference=error", short.describe())
        self.assertIn("x6: path1.gain", short.describe())
        x = short.sobol(2, 5)
        np.testing.assert_array_equal(short.decode(x).poles, typed.decode(x).poles)
        for plant in [Plant(2), Plant(8)]:
            a, b = [s.amplifier(x[0], plant) for s in (short, typed)]
            np.testing.assert_array_equal(a.loop.zeros, b.loop.zeros)

    def test_shorthand_does_not_reorder_linked_or_tapped_sections(self):
        for spec in ("vi-rrr-rrr", "vi-cc-cc", "v-rrr-rrr@0:0"):
            short = Architecture(spec)
            typed = Architecture.from_paths(*short.paths, links=short.links)
            self.assertEqual(short, typed)
            x = short.sobol(3, 229)
            np.testing.assert_array_equal(short.decode(x).response([20., 5e5]), typed.decode(x).response([20., 5e5]))

    def test_default_reference_drives_only_the_primary_voltage_path(self):
        short = Architecture("v-r-r+i-r-r")
        voltage, current = short.paths
        typed = Architecture.from_paths(replace(voltage, reference=None), replace(current, reference=None))
        self.assertEqual(typed.paths, short.paths)
        self.assertEqual([p.reference for p in typed.paths], ["error", "none"])
        direct = Architecture(short.feedback, reference="comparator")
        x = short.sobol(2, 229)
        np.testing.assert_array_equal(x, direct.sobol(2, 229))
        np.testing.assert_array_equal(short.decode(x).poles, direct.decode(x).poles)
        self.assertEqual(Architecture.transfer(Controller(poles=voltage.poles)).paths[0].reference, "comparator")

    def test_fixed_shared_and_distinct_coordinates(self):
        f = Range(20e3, 2e6, "corner")
        q = Range(1., 9.)
        space = Architecture.from_paths(Controller(
            poles=[ComplexPolePair(f, q), RealPole(1e6)],
            zeros=[ComplexZeroPair(f, q), RealZero(Range(20e3, 2e6))], gain=2.))
        self.assertEqual(space.dimension, 3)
        x = [[.5, .5, 1.]]
        values = space.values(x)
        np.testing.assert_allclose(list(values.values()), [[2e5], [3], [2e6]])
        loop = space.decode(x)
        self.assertEqual(loop.poles.shape, (1, 5))  # cancelled pair kept
        np.testing.assert_allclose(loop.response(0), 2.)
        self.assertEqual(Architecture.from_paths(Controller(poles=[RealPole(120e3)])).dimension, 0)

    def test_whole_transfer_without_lc_and_explicit_routing(self):
        path = Controller(poles=[RealPole(1e5), RealPole(2e5)],
                          zeros=[RealZero(50e3, right_half_plane=True)], gain=Range(-2., 2.))
        space = Architecture.transfer(path)
        self.assertEqual(space.order, 2)
        f = np.geomspace(20., 1e6, 51)
        s = 2j*np.pi*f
        expect = 2*(1-s/(2*np.pi*5e4))/((1+s/(2*np.pi*1e5))*(1+s/(2*np.pi*2e5)))
        for plant in (Plant(), Plant(8., 40e-6, 1e-6)):
            np.testing.assert_allclose(space.decode([[1.]], plant).response(f)[0], expect*np.exp(-s*plant.delay_s))
            np.testing.assert_allclose(space.amplifier([1.], plant).loop.response(f), expect*np.exp(-s*plant.delay_s))
        simple = Controller(poles=[RealPole(0), RealPole(Range(1e3, 4e6))],
                            zeros=[RealZero(Range(1e3, 4e6)), RealZero(Range(1e3, 4e6))])
        x = [.73926814, .40395066, .56412666]
        a, b = [Architecture.from_paths(replace(simple, reference=r)).amplifier(x)
                for r in ("error", "comparator")]
        np.testing.assert_array_equal(a.loop.poles, b.loop.poles)
        self.assertAlmostEqual(a.solve(.3).points[0].duty, .65)
        self.assertAlmostEqual(b.solve(.3).points[0].duty, .5)

    def test_typed_links_do_not_move_when_sections_cross(self):
        space = Architecture.from_paths(Controller(poles=[
            ComplexPolePair(Range(1e3, 1e6), 2.), ComplexPolePair(10e3, 3.),
        ]), links=[(1, 1)])
        # Only the first section's damping changes; its natural frequency crosses 10 kHz.
        x = [[0., 0.], [1., 0.]]
        rate = space.values(x)["link.1.1"]
        f = np.geomspace(1e3, 1e6)
        s = 2j*np.pi*f
        w = 2*np.pi*np.array([[1e3], [1e6]])
        g = 1/(1+s/(2*w)-s*rate[:, None]/w**2+(s/w)**2)
        g /= 1+s/(3*2*np.pi*1e4)+(s/(2*np.pi*1e4))**2
        g /= 1+s*30e-6/4+s**2*30e-6*680e-9
        np.testing.assert_allclose(space.decode(x).response(f), g*np.exp(-s*150e-9), rtol=1e-7)

    def test_bad_parameters(self):
        for f in (lambda: Range(0, 0), lambda: RealPole(Range(0, 1)), lambda: ComplexPolePair(1, .5),
                  lambda: RealPole(float("nan")), lambda: Controller(poles=[RealZero(100)]),
                  lambda: Architecture("current: poles=real"), lambda: Architecture("voltage: poles=real,"),
                  lambda: Architecture("voltage: poles=real zeros=pair"),
                  lambda: Architecture.from_paths(Controller(poles=[RealPole(Range(1., 10., "f"))],
                                                            zeros=[RealZero(Range(1., 11., "f"))]))):
            with self.assertRaises(ValueError):
                f()


class ProblemTests(unittest.TestCase):
    def test_slew_score_against_switching(self):
        for spec, x in (("v-r-r+u-r-r", [.74265, .60709, .67420, .57068, .60584]),
                        ("v-ir-rr", [.73636, .52757, .48454])):
            with self.subTest(spec=spec):
                tests = Measurements()
                problem = Problem(Architecture(spec), [Objective("distortion_db", -40, 50)], measurements=tests)
                score = problem.evaluate([x]).objectives["distortion_db"].item()
                obs = switching(problem.space, x, Plant(), problem.requirements)
                self.assertEqual(obs["status"], "ok")
                self.assertAlmostEqual(score, tests.distortion(obs["thd_db"], obs["imd_db"]), delta=.02)

    def test_objectives_reuse_measurements_and_preserve_diagnostics(self):
        tests = Measurements(thd=((1e3, .25),), imd_levels=(.12,), imd_tones=(18e3, 19e3),
                             bandwidth_hz=20e3, thd_target_db=-100., imd_target_db=-108.)
        problem = Problem(Space(3), [Objective("distortion_db", -50., 50.), Objective("audio_gain_db", 65., 15.)],
                          measurements=tests, requirements=Requirements(characterization_duty_range=(.35, .65),
                                                                       stability_duty_range=(.36, .64)))
        x = [[.5, .5]]
        with patch.object(Loop, "characterize", autospec=True, side_effect=Loop.characterize) as scan:
            result = problem.evaluate(x)
            scan.assert_called_once()
        d = result.diagnostics
        self.assertTrue(result.feasible.item())
        np.testing.assert_allclose(result.objectives["distortion_db"], np.maximum(d["thd_db"]+100, d["imd_db"]+108))
        np.testing.assert_allclose(result.objectives["audio_gain_db"], d["audio_gain_db"])
        self.assertIn("gain_ripple_db", d)
        with self.assertRaises(ValueError):
            Problem(problem.space, requirements=problem.requirements).evaluate(x)
        measured = switching(problem.space, x[0], Plant(), problem.requirements, measurements=tests)
        self.assertEqual(measured["status"], "ok")
        self.assertNotEqual(measured["thd_db"], switching(problem.space, x[0], Plant(), problem.requirements)["thd_db"])

    @unittest.skipUnless(find_spec("pymoo"), "requires the opt extra")
    def test_two_objectives_replay_and_physical_export(self):
        from experiments.convergence import METHODS, finalists, report, study, summarize
        from socd.opt.benchmark import optimize
        from socd.opt.search import scores

        space = Architecture.from_paths(Controller(poles=[RealPole(Range(220e3, 660e3, "pole"))],
                                                   zeros=[RealZero(Range(60e3, 210e3))]))
        problem = replace(study(3), space=space)
        result = problem.evaluate([[.5, .5]])
        normalized, cv = scores(result, problem.scales)
        self.assertFalse(cv[0])
        self.assertAlmostEqual(normalized[0, 1], (65-result.objectives["audio_gain_db"][0])/50)
        with TemporaryDirectory() as tmp:
            for method in METHODS:
                directory = Path(tmp)/f"3-229-{method}"
                kwargs = {"population": 16, "generations": 2, "seed": 229, "adaptive": 1, "switching": 1}
                row = optimize(directory, problem, method, **kwargs)
                self.assertGreater(row["hypervolume"], 0.)
                self.assertEqual(row, optimize(directory, problem, method, **kwargs, resume=True))
                record = report(directory, row, problem)
                self.assertIn("gain_at_targets", record)
                self.assertEqual(next(summarize([record]))["meets_both"], 0)
                checked = next(finalists(Path(tmp), [record]))
                self.assertAlmostEqual(checked["difference_db"] + checked["estimated_excess_db"],
                                       record["measured_excess_db"])
                with (directory/"pareto.csv").open() as stream:
                    for member in csv.DictReader(stream):
                        self.assertAlmostEqual(float(member["value.pole"]), 220e3*3**float(member["x0"]))
                with self.assertRaisesRegex(ValueError, "checkpoint"):
                    other = replace(problem, measurements=Measurements(thd_target_db=-100.))
                    optimize(directory, other, method, **kwargs, resume=True)
                changed = replace(problem, measurements=Measurements(thd_target_db=-120.))
                with self.assertRaisesRegex(ValueError, "checkpoint"):
                    optimize(directory, changed, method, **kwargs, resume=True)
