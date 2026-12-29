import io
import json
import runpy
import unittest
from contextlib import redirect_stdout
from dataclasses import asdict
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from socd import plot
from socd.cli import main
from socd.opt import (
    Architecture,
    ComplexPolePair,
    ComplexZeroPair,
    Controller,
    Objective,
    Problem,
    Range,
    RealPole,
    Resources,
    Run,
    Space,
    Study,
    evaluate,
)
from socd.sim import Loop

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def cli(*args):
    out = io.StringIO()
    with redirect_stdout(out):
        main(list(map(str, args)))
    return out.getvalue()


class ExperienceTests(unittest.TestCase):
    def test_example_models(self):
        models = EXAMPLES / "simulation"
        modes = cli("sim", models / "modes.py")
        self.assertIn("496.146 kHz", modes)
        self.assertIn("UNSTABLE", modes)
        self.assertIn("449.239 kHz", cli("sim", models / "loop.py", "--range", .1, .9))
        self.assertIn("261.913 kHz", cli("sim", models / "amplifier.py"))
        self.assertIn("NO_BRACKET", repr(Loop.from_zpk([], [], 0).solve()))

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
        from socd.opt.study import _problem

        f = Range(1e4, 1e6)
        p = Controller(poles=[ComplexPolePair(f, 1.), RealPole(2e5)], zeros=[ComplexZeroPair(f, 2.)])
        for space in (Space(6), Architecture("v-ir-rr"), Architecture.transfer(p),
                      Architecture.from_paths(p, Controller(poles=[RealPole(f)], taps=["bridge"]), links=[(2, 0)])):
            with self.subTest(space=space.feedback):
                problem = Problem(space, [Objective("audio_gain_db", 65., 15.)])
                self.assertEqual(_problem(asdict(problem)), problem)

    def test_study_limits(self):
        p = Problem(Space(3), [Objective("audio_gain_db", 65., 15.)])
        for kwargs in ({"methods": ["bad"]}, {"budgets": [128, 64]}, {"seeds": [1, 1]},
                       {"budgets": [63]}, {"simulate": 2, "verify": 1}):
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
            with patch("socd.opt.benchmark.evaluate", wraps=evaluate) as call:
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
        from socd.opt.study import _space

        self.assertEqual(_space({"order": 3, "feedback": "mixed"}), Space(3, "mixed", reference="comparator"))
        self.assertEqual(_space({"feedback": "v-r-r"}), Architecture("v-r-r", reference="comparator"))
        self.assertEqual(_space({"feedback": "v-lr-rr"}), Architecture("v-lr-rr"))
        for model in (Space(5), Architecture("v-r-r+i-r-r"), Architecture("v-r-r+i-r-r", reference="comparator")):
            self.assertEqual(_space(asdict(model)), model)

    def test_legacy_scores_are_read_only(self):
        with TemporaryDirectory() as tmp:
            plan = asdict(Study(Problem(Space(3), [Objective("audio_gain_db", 65., 15.)])))
            plan["problem"]["measurements"]["estimator"] = "static"
            (Path(tmp) / "study.json").write_text(json.dumps({"version": 1, **plan}))
            run = Run.open(tmp)
            self.assertEqual(run.status()["evaluations"], 0)
            with self.assertRaisesRegex(ValueError, "scoring"):
                run.resume()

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
            with patch("socd.opt.benchmark.optimize", side_effect=AssertionError("reran search")):
                parallel.resume(resources=Resources(1))
            with self.assertRaisesRegex(ValueError, "backend"):
                parallel.resume(resources=Resources(2, 1))

    def test_cli_and_retrieval(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "lead"
            example = EXAMPLES / "optimization/lead.py"
            self.assertIn("128 screens", cli("opt", "describe", example))
            self.assertIn("complete", cli("opt", "run", example, "--out", root))
            with patch("runpy.run_path", side_effect=AssertionError("ran Python")):
                self.assertIn("128/128", cli("opt", "watch", root))
                self.assertIn("complete", cli("opt", "runs", tmp))
                self.assertIn("simulated THD", cli("opt", "report", root))
                self.assertIn("complete", cli("opt", "resume", root))
                run = Run.open(root)
                self.assertEqual(len(run.finalists()), 4)
                front = run.pareto()
                self.assertIn(front[0].id, cli("opt", "pareto", root))
                for row in (front[0], run.finalists()[0]):
                    c = run.candidate(row.id)
                    self.assertEqual(c.coordinates, row.coordinates)
                    self.assertEqual(c.switching, row.switching)
                    self.assertIn("pole_hz", cli("opt", "candidate", root, c.id))
                    freq = [20, 20e3, 5e5]
                    expected = run.study.problem.space.decode([c.coordinates]).response(freq)[0]
                    np.testing.assert_allclose(c.loop().response(freq), expected, rtol=1e-8)
