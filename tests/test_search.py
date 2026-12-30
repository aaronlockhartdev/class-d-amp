import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event
from unittest.mock import MagicMock, patch

import numpy as np

from socd.opt import Architecture, Evaluation, Plant, Problem, Space, Study

if find_spec("pymoo"):
    from experiments.neighborhood import refine
    from socd.opt.archive import Archive
    from socd.opt.benchmark import optimize, schedule
    from socd.opt.search import METHODS, Front, Search, scores


def synthetic(problem, points, **kwargs):
    # A cheap deterministic tradeoff for testing replay, independent of the simulator.
    a, b = points[:, :2].T
    values = (-100 + 10*a, -90 - 20*b, 40 + 5*a, 5*b, .9 - .1*a)
    objectives = dict(zip(list(problem.scales)[:5], values, strict=True))
    if len(problem.plants) > 1:
        objectives["idle_spread_hz"] = a*1e5
    diagnostics = {"idle_hz": 4e5 + a*2e5, "stable_modulation": .9 - .1*a, "stable_competitor": b > .5}
    return Evaluation(objectives, {"limit": a + b - 1.5}, diagnostics)


@unittest.skipUnless(find_spec("pymoo"), "requires the opt extra")
class AlgorithmTests(unittest.TestCase):
    def test_streams_overlap_but_results_keep_submission_order(self):
        ready = Barrier(4, timeout=5)
        last = Event()

        def search(i):
            ready.wait()
            if i == 3:
                last.set()
            self.assertTrue(last.wait(timeout=5))
            return i

        cupy = MagicMock()
        with patch.dict("sys.modules", cupy=cupy):
            self.assertEqual(list(schedule(search, range(4), 4)), list(range(4)))
            self.assertEqual(cupy.cuda.Stream.call_count, 4)
            cupy.cuda.Stream.assert_called_with(non_blocking=True)
            self.assertEqual(list(schedule(int, ["7"], 1)), [7])
            self.assertEqual(cupy.cuda.Stream.call_count, 4)

    def test_fixed_budget_initial_population_and_repeatability(self):
        space = Space(5)
        net = space.sobol(6, 229)
        for method in METHODS:
            with self.subTest(method=method):
                a, b = [Search(Problem(space), method, population=16) for _ in range(2)]
                volume = 0.
                for i in range(4):
                    x = a.ask()
                    np.testing.assert_array_equal(x, b.ask())
                    if i == 0 or method == "sobol":
                        np.testing.assert_array_equal(x, net[i*16:(i+1)*16])
                    self.assertEqual(x.shape, (16, space.dimension))
                    self.assertTrue(((x >= 0) & (x <= 1)).all())
                    result = synthetic(Problem(space), x)
                    if i == 0:
                        result.objectives["thd_db"][:] = np.nan
                    for search in (a, b):
                        search.tell(x, result)
                    if not i:
                        self.assertEqual(len(a.front.points), 0)
                    self.assertGreaterEqual(a.front.hypervolume + 1e-12, volume)
                    volume = a.front.hypervolume
                self.assertGreater(volume, 0.)
                self.assertTrue(synthetic(Problem(space), a.front.points).feasible.all())

    def test_constraint_handling_and_batch_order(self):
        search = Search(Problem(Space(3)), "nsga2", population=16)
        x = search.ask()
        result = synthetic(search.problem, x)
        result.objectives["imd_db"][0] = np.nan
        result.constraints["limit"][1] = np.nan
        _, violations = scores(result, search.scales)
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
            Search(Problem(Space(3)), "nsga2", population=17)

    def test_archive_and_reference_volume(self):
        front = Front(np.empty((0, 1)), np.empty((0, 2)))
        front.update(np.arange(3)[:, None], np.array([[.4, .6], [.6, .4], [.7, .7]]))
        self.assertAlmostEqual(front.hypervolume, .32)
        front.update(np.array([[3], [4], [5]]), np.array([[.3, .3], [.3, .3], [1.5, 0.]]))
        self.assertAlmostEqual(front.hypervolume, .49)
        self.assertEqual(len(front.points), 2)
        np.testing.assert_array_equal(front.shortlist(1), [[3]])

    def test_equal_starts_share_one_scan_without_sharing_search_state(self):
        study = Study(Problem(Space(3)), methods=('sobol', 'nsga2'), seeds=(229, 230),
                      budgets=(16, 32), population=16)
        with TemporaryDirectory() as tmp, patch.object(Problem, 'evaluate', autospec=True, side_effect=synthetic) as scan:
            run = study.run(Path(tmp)/'study')
            self.assertEqual(scan.call_count, 6)  # two starts plus four independent second generations
            self.assertEqual(len(run.history()), 8)
            run.resume()
            self.assertEqual(scan.call_count, 6)

    def test_shared_first_front_reuses_verification_across_methods(self):
        study = Study(Problem(Space(3)), methods=('sobol', 'nsga2'), budgets=(16,),
                      population=16, adaptive=3, switching=1)
        with (TemporaryDirectory() as tmp, patch.object(Problem, 'evaluate', autospec=True, side_effect=synthetic) as scan,
              patch('socd.opt.benchmark.switching', return_value={'status': 'ok'}) as check):
            run = study.run(Path(tmp)/'study')
            self.assertEqual([len(c.args[1]) for c in scan.call_args_list], [16, 3])
            self.assertEqual(check.call_count, 1)
            self.assertEqual(len(list(run.switching())), 2)

    def test_survivors_keep_rechecks_and_switching_results_when_reordered(self):
        from socd.opt.benchmark import _inline, _verify
        from socd.opt.screen import DEFAULT_OPTIONS

        problem = Problem(Space(3))
        points = np.array([[.1, .2], [.2, .3], [.3, .4]])
        adaptive, measured = {}, {}
        with (TemporaryDirectory() as tmp, patch.object(Problem, 'evaluate', autospec=True, side_effect=synthetic) as scan,
              patch('socd.opt.benchmark.switching', return_value={'status': 'ok'}) as check):
            for n, indices in enumerate(([0, 1], [1, 2], [2, 1]), start=1):
                front = Front(points[indices], np.zeros((2, 5)))
                report, tests = _verify(Path(tmp), problem, front, n, 2, 2, DEFAULT_OPTIONS,
                                        adaptive_rows=adaptive, measurements=measured)
                self.assertEqual(report['passed'], 2)
                self.assertEqual(_inline(tests), 2)
                with np.load(Path(tmp)/'adaptive'/f'{n:06d}.npz') as saved:
                    np.testing.assert_array_equal(saved['objectives/thd_db'], -100+10*saved['points'][:, 0])
            self.assertEqual([len(c.args[1]) for c in scan.call_args_list], [2, 1])
            self.assertEqual(check.call_count, 3)

    def test_increasing_budgets_advance_one_front_once_per_batch(self):
        study = Study(Problem(Space(3)), methods=("sobol",), budgets=(16, 32, 48, 64), population=16)
        with (TemporaryDirectory() as tmp,
              patch.object(Problem, "evaluate", autospec=True, side_effect=synthetic),
              patch.object(Search, "tell", autospec=True, side_effect=Search.tell) as tell,
              patch.object(Front, "update", autospec=True, side_effect=Front.update) as update):
            run = study.run(Path(tmp) / "study")
            self.assertEqual(tell.call_count, 4)
            self.assertEqual(update.call_count, 4)
            self.assertEqual(len({id(c.args[0]) for c in update.call_args_list}), 1)
            self.assertEqual(len(run.history()), 4)
            for candidate in run.pareto():
                self.assertEqual(run.candidate(candidate.id).coordinates, candidate.coordinates)

    def test_archives_record_the_reference_route(self):
        archive = Archive(Problem(Space(3)))
        for route in ("error", "comparator"):
            space = Space(3, reference=route)
            x = np.full((1, space.dimension), .5)
            archive.update(space, x, synthetic(Problem(space), x))
        self.assertEqual(len({row["architecture"] for row in archive.rows()}), 2)

    def test_resume_only_evaluates_new_batches(self):
        with TemporaryDirectory() as tmp, patch.object(Problem, "evaluate", autospec=True, side_effect=synthetic) as evaluate:
            for method in METHODS:
                folder = Path(tmp) / method
                kwargs = {"problem": Problem(Space(3)), "method": method, "population": 16, "seed": 229}
                optimize(folder, **kwargs, generations=3)
                evaluate.reset_mock()
                extended = optimize(folder, **kwargs, generations=5, resume=True, adaptive=3)
                self.assertEqual(evaluate.call_count, 3)
                self.assertEqual(extended["evaluations"], 80)
                self.assertEqual(extended["passed"], 3)
                evaluate.reset_mock()
                self.assertEqual(extended, optimize(folder, **kwargs, generations=5, resume=True, adaptive=3))
                evaluate.assert_not_called()
                with self.assertRaises(FileExistsError):
                    optimize(folder, **kwargs, generations=5)
                with self.assertRaises(ValueError):
                    optimize(folder, **{**kwargs, "seed": 230}, generations=5, resume=True)

    def test_switching_requires_adaptive_passes_and_all_corners(self):
        problem = Problem(Space(3), plants=(Plant(), Plant(None), Plant(8.)))
        kwargs = {"problem": problem, "method": "sobol", "population": 16, "generations": 1,
                  "seed": 229, "adaptive": 3, "switching": 1}
        with TemporaryDirectory() as tmp, patch("socd.opt.benchmark.switching") as check:
            folder = Path(tmp) / "run"
            check.side_effect = [{"status": "ok"}, {"status": "off_target"}]
            summary = optimize(folder, **kwargs)
            self.assertEqual(summary["simulated"], 1)
            self.assertEqual(summary["on_target"], 0)
            self.assertEqual([call.args[2] for call in check.call_args_list], [Plant(), Plant(8.)])
            self.assertEqual(summary, optimize(folder, **kwargs, resume=True))
            self.assertEqual(check.call_count, 2)
            with self.assertRaises(ValueError):
                optimize(folder, **{**kwargs, "adaptive": 0})

    def test_order_is_a_cross_architecture_objective_not_a_penalty(self):
        archive = Archive(Problem(Space(3)))
        # Equal performance at orders 3 and 4. Order 5 buys a real improvement.
        for space, score in [(Space(3), -100.), (Architecture("v-r-r+i-r-r"), -100.), (Space(5), -110.)]:
            points = np.full((3, space.dimension), .5)
            points[:, 0] = [.1, .2, .3]
            result = synthetic(Problem(space), points)
            for name, values in result.objectives.items():
                values[:] = score if name == "thd_db" else values[0]
            result.objectives["thd_db"][1:] += [1, 2]
            result.diagnostics["idle_hz"][:] = [410e3, 540e3, 545e3]
            result.diagnostics["stable_modulation"][:] = .9
            other = Archive(Problem(space))
            other.update(space, points, result)
            archive.merge(other)
        rows = archive.rows()
        self.assertEqual({r["order"] for r in rows if r["pareto"]}, {3, 5})
        self.assertEqual(len(rows), 6)  # Two niches per structure, including dominated ones.
        self.assertTrue(all(r["cell"] for r in rows))
        self.assertEqual(len(archive.centers(Space(3), 2)), 2)
        self.assertNotIn(-98., [r["thd_db"] for r in rows])

    def test_refinement_is_local_and_replayable(self):
        space = Architecture("v-r-r+i-r-r")
        plants = (Plant(), Plant(6.))
        kwargs = {"problem": Problem(space, plants=plants), "method": "moead", "population": 16,
                  "generations": 2, "seed": 229, "count": 2, "adaptive": 4}
        with TemporaryDirectory() as tmp, patch.object(Problem, "evaluate", autospec=True, side_effect=synthetic) as check:
            folder = Path(tmp) / "run"
            summary, archives = refine(folder, **kwargs)
            self.assertEqual(summary["local_evaluations"], 32)
            self.assertEqual(set(archives), {"global", "local", "adaptive"})
            self.assertEqual([call.args[0].plants for call in check.call_args_list],
                             [plants[:1], plants[:1], plants, plants, plants])
            centers = archives["global"].centers(space, 2)
            for i, center in enumerate(centers):
                x = check.call_args_list[2+i].args[1]
                np.testing.assert_array_equal(x[0], center)
                self.assertTrue(((0 <= x) & (x <= 1)).all())
                self.assertLessEqual(abs(x-center).max(), .04)
            check.reset_mock()
            repeated, replay = refine(folder, resume=True, **kwargs)
            self.assertEqual(summary, repeated)
            for key, archive in archives.items():
                self.assertEqual(archive.rows(), replay[key].rows())
            check.assert_not_called()
            with self.assertRaises(ValueError):
                refine(folder, radius=.1, resume=True, **kwargs)

    def test_empty_archive_does_not_launch_refinement(self):
        def failed(*args, **kwargs):
            result = synthetic(*args, **kwargs)
            result.constraints["limit"][:] = np.nan
            return result

        with TemporaryDirectory() as tmp, patch.object(Problem, "evaluate", autospec=True, side_effect=failed) as check:
            summary, _ = refine(Path(tmp)/"empty", Problem(Architecture("v-r-r")), "sobol", population=16,
                                generations=1, seed=1, count=2, adaptive=3, switching=1)
            self.assertEqual(check.call_count, 1)
            self.assertEqual(summary["local_evaluations"], 0)
            self.assertEqual(summary["simulated"], 0)

    def test_multi_plant_search(self):
        problem = Problem(Space(3), plants=(Plant(), Plant(3.5)))
        search = Search(problem, "nsga3", population=16)
        points = search.ask()
        result = problem.evaluate(points)
        search.tell(points, result)
        self.assertEqual(search.names[-1], "idle_spread_hz")
        self.assertGreater(len(search.front.points), 0)
        self.assertEqual(search.passed, result.feasible.sum())
