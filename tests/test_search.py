import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from optimizer import Evaluation, Requirements, Space

if find_spec("pymoo"):
    from optimizer.benchmark import run
    from optimizer.search import METHODS, SCALES, Front, Search, scores


def synthetic(space, points, **kwargs):
    # A cheap deterministic tradeoff for testing replay, independent of the simulator.
    a, b = points[:, :2].T
    values = (-100 + 10*a, -90 - 20*b, -40 - 5*a, 5*b, -.9 + .1*a)
    objectives = dict(zip(list(SCALES)[:5], values, strict=True))
    return Evaluation(objectives, {"limit": a + b - 1.5}, {})


@unittest.skipUnless(find_spec("pymoo"), "requires the search dependency group")
class AlgorithmTests(unittest.TestCase):
    def test_fixed_budget_initial_population_and_repeatability(self):
        space = Space(5)
        net = space.sobol(6, 229)
        for method in METHODS:
            with self.subTest(method=method):
                a, b = [Search(space, method, population=16) for _ in range(2)]
                volume = 0.
                for i in range(4):
                    x = a.ask()
                    np.testing.assert_array_equal(x, b.ask())
                    if i == 0 or method == "sobol":
                        np.testing.assert_array_equal(x, net[i*16:(i+1)*16])
                    self.assertEqual(x.shape, (16, space.dimension))
                    self.assertTrue(((x >= 0) & (x <= 1)).all())
                    result = synthetic(space, x)
                    if i == 0:
                        result.objectives["thd_db"][:] = np.nan
                    for search in (a, b):
                        search.tell(x, result)
                    if not i:
                        self.assertEqual(len(a.front.points), 0)
                    self.assertGreaterEqual(a.front.hypervolume + 1e-12, volume)
                    volume = a.front.hypervolume
                self.assertGreater(volume, 0.)
                self.assertTrue(synthetic(space, a.front.points).feasible.all())

    def test_constraint_handling_and_batch_order(self):
        search = Search(Space(3), "nsga2", population=16)
        x = search.ask()
        result = synthetic(search.space, x)
        result.objectives["imd_db"][0] = np.nan
        result.constraints["limit"][1] = np.nan
        _, violations = scores(result, search.names)
        np.testing.assert_array_equal(violations == 0., result.feasible)
        self.assertTrue(np.isfinite(violations).all())
        with self.assertRaises(RuntimeError):
            search.ask()
        with self.assertRaises(ValueError):
            search.tell(x[::-1], result)
        search.tell(x, result)
        with self.assertRaises(ValueError):
            search.tell(x, result)
        with self.assertRaises(ValueError):
            Search(Space(3), "nsga2", population=17)

    def test_archive_and_reference_volume(self):
        front = Front(np.empty((0, 1)), np.empty((0, 2)))
        front.update(np.arange(3)[:, None], np.array([[.4, .6], [.6, .4], [.7, .7]]))
        self.assertAlmostEqual(front.hypervolume, .32)
        front.update(np.array([[3], [4], [5]]), np.array([[.3, .3], [.3, .3], [1.5, 0.]]))
        self.assertAlmostEqual(front.hypervolume, .49)
        self.assertEqual(len(front.points), 2)
        np.testing.assert_array_equal(front.shortlist(1), [[3]])

    def test_resume_only_evaluates_new_batches(self):
        with TemporaryDirectory() as tmp, patch("optimizer.benchmark.evaluate", side_effect=synthetic) as evaluate:
            for method in METHODS:
                folder = Path(tmp) / method
                kwargs = {"space": Space(3), "method": method, "population": 16, "seed": 229,
                          "requirements": Requirements()}
                run(folder, **kwargs, generations=3)
                evaluate.reset_mock()
                extended = run(folder, **kwargs, generations=5, resume=True, verify=3)
                self.assertEqual(evaluate.call_count, 3)
                self.assertEqual(extended["evaluations"], 80)
                self.assertEqual(extended["passed"], 3)
                evaluate.reset_mock()
                self.assertEqual(extended, run(folder, **kwargs, generations=5, resume=True, verify=3))
                evaluate.assert_not_called()
                with self.assertRaises(FileExistsError):
                    run(folder, **kwargs, generations=5)
                with self.assertRaises(ValueError):
                    run(folder, **{**kwargs, "seed": 230}, generations=5, resume=True)

    def test_switching_requires_adaptive_passes_and_all_corners(self):
        from optimizer import Plant

        kwargs = {"space": Space(3), "method": "sobol", "population": 16, "generations": 1, "seed": 229,
                  "requirements": Requirements(), "plants": (Plant(), Plant(8.)), "verify": 3, "simulate": 1}
        with TemporaryDirectory() as tmp, patch("optimizer.benchmark.switching") as check:
            folder = Path(tmp) / "run"
            check.side_effect = [{"status": "ok"}, {"status": "off_target"}]
            summary = run(folder, **kwargs)
            self.assertEqual(summary["simulated"], 1)
            self.assertEqual(summary["on_target"], 0)
            self.assertEqual([call.args[2] for call in check.call_args_list], list(kwargs["plants"]))
            self.assertEqual(summary, run(folder, **kwargs, resume=True))
            self.assertEqual(check.call_count, 2)
            with self.assertRaises(ValueError):
                run(folder, **{**kwargs, "verify": 0})

    def test_multi_plant_search(self):
        from optimizer import Plant, evaluate

        search = Search(Space(3), "nsga3", population=16, corners=True)
        points = search.ask()
        result = evaluate(search.space, points, plants=(Plant(), Plant(3.5)))
        search.tell(points, result)
        self.assertEqual(search.names[-1], "idle_spread_hz")
        self.assertGreater(len(search.front.points), 0)
        self.assertEqual(search.passed, result.feasible.sum())
