import io
import json
import runpy
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict, replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from socd import plot
from socd._files import output, run_directory
from socd.cli import main
from socd.opt import (
    Architecture,
    ComplexPolePair,
    ComplexZeroPair,
    Controller,
    Objective,
    Plant,
    Problem,
    Range,
    RealPole,
    Resources,
    Run,
    Space,
    Study,
)
from socd.sim import Loop

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def cli(*args):
    out = io.StringIO()
    with redirect_stdout(out):
        main(list(map(str, args)))
    return out.getvalue()


class ExperienceTests(unittest.TestCase):
    def test_workbench_launcher(self):
        with patch("socd.cli.find_spec", return_value=True), patch("socd.cli.os.execv") as launch:
            cli("opt", "workbench")
            python, command = launch.call_args.args
            self.assertEqual(command[:5], [python, "-m", "marimo", "run", "--token"])
            self.assertTrue(Path(command[5]).is_file())
        error = io.StringIO()
        with patch("socd.cli.find_spec", return_value=None), redirect_stderr(error), self.assertRaises(SystemExit):
            cli("opt", "workbench")
        self.assertIn("socd[workbench]", error.getvalue())

    def test_method_guide(self):
        from socd.opt.study import METHODS

        guide = cli("opt", "methods")
        for name in METHODS:
            self.assertIn(name, guide)
        self.assertNotIn("\x1b", guide)

    def test_output_policy(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "report.csv"
            with output(path) as temp:
                temp.write_text("original")
            with self.assertRaises(FileExistsError), output(path):
                self.fail("existing file should be refused before work starts")
            with self.assertRaises(InterruptedError), output(path, force=True) as temp:
                temp.write_text("partial")
                raise InterruptedError
            self.assertEqual(path.read_text(), "original")
            with output(path, force=True) as temp:
                temp.write_text("complete")
            self.assertEqual(path.read_text(), "complete")
            folder = run_directory(Path(tmp)/"experiment", "ranking", {"source": "a"})
            run_directory(folder, "ranking", {"source": "a"}, resume=True)
            for name, source in [("ranking", "b"), ("robustness", "a")]:
                with self.assertRaisesRegex(ValueError, "incompatible"):
                    run_directory(folder, name, {"source": source}, resume=True)

    def test_objectives_validate_before_creating_a_study(self):
        with self.assertRaisesRegex(ValueError, "audio_gain_db"):
            Problem(Space(3), [Objective("audio_gain", 60., 10.)])
        single = Problem(Space(3))
        multi = replace(single, plants=(Plant(), Plant(8)))
        self.assertIn("idle_spread_hz", multi.scales)
        self.assertEqual(replace(multi, plants=single.plants), single)
        with self.assertRaisesRegex(ValueError, "idle_spread_hz"):
            replace(single, objectives=[Objective("idle_spread_hz", 0, 100)])
        self.assertIn("maximize audio_gain_db", Study(single).describe())

    def test_example_models(self):
        models = EXAMPLES / "simulation"
        modes = cli("sim", models / "modes.py")
        self.assertIn("496.146 kHz", modes)
        self.assertIn("UNSTABLE", modes)
        self.assertIn("449.239 kHz", cli("sim", models / "loop.py", "--range", .1, .9))
        self.assertIn("261.913 kHz", cli("sim", models / "amplifier.py"))
        self.assertIn("NO_BRACKET", repr(Loop.from_zpk([], [], 0).solve()))

    @unittest.skipUnless(find_spec("matplotlib"), "requires plot extra")
    def test_plot_requires_explicit_overwrite(self):
        from matplotlib import pyplot as plt

        self.addCleanup(plt.close, "all")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "figures" / "modes.svg"
            args = ("sim", EXAMPLES / "simulation/modes.py", "--out", path)
            self.assertIn(str(path), cli(*args))
            path.write_text("previous")
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli(*args)
            self.assertEqual(path.read_text(), "previous")
            cli(*args, "--force")
            self.assertIn("<svg", path.read_text())

    @unittest.skipUnless(find_spec("matplotlib"), "requires plot extra")
    def test_views_do_not_solve(self):
        from matplotlib import pyplot as plt

        model = runpy.run_path(str(EXAMPLES / "simulation/loop.py"))["model"]
        result = model.characterize((.1, .9))
        batch = Loop.from_zpk([], [-1e5], 1e5, delay=[1e-6, 2e-6]).solve()
        with patch.object(Loop, "_scan", side_effect=AssertionError("implicit solve")):
            self.assertEqual(plot.characteristics(result).shape, (3, 2))
            self.assertEqual(plot.characteristics(batch, row=1).shape, (3, 2))
            axes = plot.compare({"first": result, "second": result})
            self.assertEqual(len(axes[0].lines), 2)
            self.assertIn("confirmed stable", repr(result))
        plt.close("all")

    def test_saved_spaces_preserve_shared_coordinates(self):
        from socd.opt.study import _problem, problem_spec

        f = Range(1e4, 1e6)
        p = Controller(poles=[ComplexPolePair(f, 1.), RealPole(2e5)], zeros=[ComplexZeroPair(f, 2.)])
        for space in (Space(6), Architecture("v-ir-rr"), Architecture.transfer(p),
                      Architecture.from_paths(p, Controller(poles=[RealPole(f)], taps=["bridge"]), links=[(2, 0)])):
            with self.subTest(space=space.feedback):
                problem = Problem(space, [Objective("audio_gain_db", 65., 15.)])
                self.assertEqual(_problem(problem_spec(problem)), problem)

    def test_study_limits(self):
        p = Problem(Space(3), [Objective("audio_gain_db", 65., 15.)])
        for kwargs in ({"methods": ["bad"]}, {"budgets": [128, 64]}, {"seeds": [1, 1]},
                       {"budgets": [63]}, {"switching": 2, "adaptive": 1}):
            with self.assertRaises(ValueError):
                Study(p, **kwargs)


@unittest.skipUnless(find_spec("pymoo"), "requires opt extra")
class StudyTests(unittest.TestCase):
    def test_study_examples(self):
        for example in sorted((EXAMPLES / "studies").glob("*.py")):
            with self.subTest(study=example.name):
                study = runpy.run_path(str(example))["study"]
                with TemporaryDirectory() as tmp:
                    run = Study(study.problem, population=16, budgets=[16]).run(Path(tmp) / "probe")
                    self.assertEqual(run.status()["state"], "complete")
                    self.assertEqual(run.study.problem, study.problem)

    def test_interrupt_resume_and_reopen(self):
        study = Study(Problem(Space(3), [Objective("audio_gain_db", 65., 15.)]),
                      population=16, budgets=[16, 48], methods=["sobol"])
        seen = []

        def stop(run):
            status = run.status()
            self.assertEqual(status["state"], "running")
            with self.assertRaisesRegex(RuntimeError, "writer"):
                run.resume()
            if status["evaluations"] == 32:
                raise KeyboardInterrupt

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "interrupted"
            with self.assertRaises(KeyboardInterrupt):
                study.run(path, progress=stop)
            run = Run.open(path)
            self.assertEqual(run.status()["state"], "stopped")
            self.assertEqual(run.status()["evaluations"], 32)
            with patch.object(Problem, "evaluate", autospec=True, side_effect=Problem.evaluate) as call:
                run.resume(progress=lambda r: seen.append(r.status()["evaluations"]))
                self.assertEqual(call.call_count, 1)
                run.resume()
                self.assertEqual(call.call_count, 1)
            self.assertEqual(seen, [48, 48])
            self.assertEqual(len(run.history()), 3)
            self.assertEqual(len(run.summary()), 2)
            self.assertEqual(run.status()["state"], "complete")
            with self.assertRaises(FileExistsError):
                study.run(path)
            with self.assertRaises(ValueError):
                run.candidate("../bad:1:0")

    def test_saved_reference_survives_changes_to_defaults(self):
        from socd.opt.study import _space, space_spec

        for model in (Space(5), Architecture("v-r-r+i-r-r"), Architecture("v-r-r+i-r-r", reference="comparator")):
            spec = space_spec(model)
            self.assertNotIn("_slots", spec)
            self.assertEqual(_space(json.loads(json.dumps(spec))), model)

    def test_old_study_format_is_rejected(self):
        with TemporaryDirectory() as tmp:
            plan = asdict(Study(Problem(Space(3), [Objective("audio_gain_db", 65., 15.)])))
            plan["problem"]["measurements"]["estimator"] = "static"
            (Path(tmp) / "study.json").write_text(json.dumps({"version": 1, **plan}))
            with self.assertRaisesRegex(ValueError, "format"):
                Run.open(tmp)

    def test_resource_pipeline_matches_serial_study(self):
        study = runpy.run_path(str(EXAMPLES / "optimization/lead.py"))["study"]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(ValueError):
                study.run(root / "invalid", workers=1, resources=Resources(2))
            self.assertFalse((root / "invalid").exists())
            serial = study.run(root / "serial")
            parallel = study.run(root / "parallel", resources=Resources(2))
            self.assertEqual(parallel.status()["state"], "complete")
            self.assertEqual(len(parallel.finalists()), 4)
            for a, b in zip(serial.summary(), parallel.summary(), strict=True):
                for k in ("seconds", "adaptive_seconds"):
                    a.pop(k)
                    b.pop(k)
                self.assertEqual(a, b)
            for a, b in zip(serial.finalists(), parallel.finalists(), strict=True):
                self.assertEqual(a.coordinates, b.coordinates)
                self.assertEqual(a.switching, b.switching)
            with patch("socd.opt.benchmark.Trial", side_effect=AssertionError("reran search")):
                parallel.resume(resources=Resources(1))
            with self.assertRaisesRegex(ValueError, "backend"):
                parallel.resume(resources=Resources(2, 1))

    def test_adaptive_without_switching_and_foreign_resume(self):
        from socd.opt import benchmark

        study = Study(Problem(Space(3)), methods=["sobol"], population=16, budgets=[16], adaptive=2)
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "study"
            run = study.run(root)
            self.assertEqual(run.finalists(), [])
            checks = run.rechecks()
            self.assertEqual(len(checks), 2)
            self.assertIn(checks[0].id, cli("opt", "adaptive", root))
            self.assertTrue((root / "sobol-229/screen/000001.npz").exists())
            self.assertFalse((root / "sobol-229/switching").exists())
            with np.load(root / "sobol-229/adaptive/000001.npz") as data:
                for i, candidate in enumerate(checks):
                    self.assertEqual(candidate.coordinates, tuple(data["points"][i]))
                    self.assertEqual(candidate.adaptive.objectives["thd_db"], data["objectives/thd_db"][i])
                    self.assertEqual(candidate.screen.objectives, candidate.metrics)
            summary = run.summary()
            self.assertIsInstance(summary[0]["evaluations"], int)
            self.assertIsInstance(run.history()[0]["hypervolume"], float)
            err = io.StringIO()
            with (patch("sys.argv", ["benchmark", "--out", str(root), "--resume"]),
                  redirect_stderr(err), self.assertRaises(SystemExit)):
                benchmark.main()
            self.assertIn("incompatible checkpoint", err.getvalue())
            self.assertEqual(run.summary(), summary)
            self.assertEqual(run.status()["state"], "complete")
            legacy = Path(tmp) / "old"
            legacy.mkdir()
            (legacy / "study.json").write_text('{"version":1}')
            with redirect_stderr(err):
                self.assertIn("complete", cli("opt", "runs", tmp))
            self.assertIn("Skipping", err.getvalue())

    def test_confirmed_overwrite_archives_only_idle_studies(self):
        study = Study(Problem(Space(3)), population=16, budgets=[16])
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "lead"
            unrelated = Path(tmp) / "other"
            unrelated.mkdir()
            with self.assertRaisesRegex(ValueError, "no study"):
                study.run(unrelated, overwrite="other")

            def locked(run):
                with self.assertRaisesRegex(RuntimeError, "writer"):
                    study.run(root, overwrite="lead")

            study.run(root, progress=locked)
            alias = Path(tmp) / "link"
            alias.symlink_to(root, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "symlink"):
                study.run(alias, overwrite="link")
            with self.assertRaises(FileExistsError):
                study.run(root)
            args = ("opt", "run", EXAMPLES / "optimization/lead.py", "--out", root, "--overwrite")
            with (patch("builtins.input", return_value="wrong"), redirect_stderr(io.StringIO()),
                  self.assertRaises(SystemExit)):
                cli(*args)
            self.assertFalse((root.parent / ".replaced").exists())
            self.assertEqual(Run.open(root).study, study)
            with patch("builtins.input", return_value="lead"):
                cli(*args)
            backup, = (root.parent / ".replaced").iterdir()
            self.assertEqual(Run.open(backup).study, study)
            self.assertEqual(Run.open(backup).status()["state"], "complete")
            self.assertEqual(Run.open(root).status()["total"], 128)
            with patch("socd.cli.find_spec", return_value=True), patch("socd.cli.os.execv") as launch:
                cli("opt", "workbench", root)
            self.assertEqual(launch.call_args.args[1][-3:], ["--", "--directory", str(root.absolute())])

    def test_cli_and_retrieval(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "lead"
            example = EXAMPLES / "optimization/lead.py"
            self.assertIn("128 screens", cli("opt", "describe", example))
            self.assertIn("complete", cli("opt", "run", example, "--out", root))
            with patch("runpy.run_path", side_effect=AssertionError("ran Python")):
                run = Run.open(root)
                final = run.status()
                active = {**final, "state": "running", "evaluations": 64}
                with patch.object(Run, "status", side_effect=[active, final]), patch("socd.cli.sleep"):
                    watched = cli("opt", "watch", root)
                self.assertIn("64/128", watched)
                self.assertIn("128/128", watched)
                self.assertIn("Screen HV", watched)
                self.assertNotIn("\x1b", watched)
                self.assertIn("complete", cli("opt", "runs", tmp))
                self.assertIn("simulated THD", cli("opt", "report", root))
                self.assertIn("complete", cli("opt", "resume", root))
                self.assertEqual(len(run.finalists()), 4)
                rejected = run.candidate("sobol-229:1:0")
                self.assertFalse(rejected.feasible)
                self.assertIn("idle_high", rejected.constraints)
                self.assertIn("idle_hz", rejected.diagnostics)
                self.assertIn("REJECTED: idle_high", cli("opt", "candidate", root, rejected.id))
                with self.assertRaisesRegex(ValueError, "expected a candidate ID"):
                    run.candidate("bad")
                selected = run.candidate("sobol-229:4:0")
                self.assertTrue(selected.adaptive.feasible)
                self.assertEqual(selected.switching[0]["checkpoint"], 4)
                self.assertAlmostEqual(selected.switching[0]["thd_db"], -91.65, places=2)
                self.assertIn(selected.id, {c.id for c in run.finalists()})
                with patch("numpy.load", side_effect=AssertionError("scanned checkpoints")):
                    front = run.pareto()
                self.assertIn(front[0].id, cli("opt", "pareto", root))
                for row in (front[0], run.finalists()[0]):
                    with patch("numpy.load", wraps=np.load) as load:
                        c = run.candidate(row.id)
                        load.assert_called_once()
                    self.assertEqual(c.coordinates, row.coordinates)
                    self.assertEqual(c.switching, row.switching)
                    self.assertIn("pole_hz", cli("opt", "candidate", root, c.id))
                    freq = [20, 20e3, 5e5]
                    expected = run.study.problem.space.decode([c.coordinates]).response(freq)[0]
                    np.testing.assert_allclose(c.loop().response(freq), expected, rtol=1e-8)
