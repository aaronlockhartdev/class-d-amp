"""Exercise marimo's reactive cells without starting a server or writing to user runs."""
import unittest
from contextlib import chdir
from importlib.util import find_spec
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from socd.opt import Problem, Run, Study


@unittest.skipUnless(all(find_spec(p) for p in ("marimo", "pymoo", "matplotlib")), "requires workbench extra")
class NotebookTests(unittest.TestCase):
    def test_advanced_preview_and_validation(self):
        from socd.opt.study import METHOD_GUIDE, METHODS
        from socd.opt.workbench import app

        with TemporaryDirectory() as tmp, chdir(tmp), patch.object(Study, "run") as start:
            outputs, default = app.run()
            self.assertFalse(default["show_advanced"].value)
            self.assertIn("2 searches × 64 screens each", "".join(getattr(o, "text", "") for o in outputs))
            self.assertIn("Compare methods", default["controls"].text)
            for description in METHOD_GUIDE.values():
                self.assertIn(description, default["controls"].text)
            for key in ("loads", "seeds", "budgets"):
                self.assertIn("data-debounce='true'", default["basic"][key].text)
            self.assertEqual(tuple(default["methods"].value), METHODS)
            self.assertEqual(default["study"].methods, ("sobol", "nsga2"))
            self.assertEqual(default["study"].evaluations, 128)
            self.assertEqual(default["study"].problem.requirements.stability_duty_range, (.1, .9))
            self.assertIn("10% to 90% duty", "".join(getattr(o, "text", "") for o in outputs))
            basic = dict(default["basic"].value, modulation=76, seeds="11, 12", loads="6.5, 8", budgets="32, 96")
            advanced = dict(default["advanced"].value, population=32, reference="comparator", inductance=24,
                            capacitance=470, delay=120, idle=[350, 650], radius=.96, thd=-105, imd=-112)
            settings = {"basic": SimpleNamespace(value=basic), "advanced": SimpleNamespace(value=advanced),
                        "methods": SimpleNamespace(value={"gde3": True, "sobol": False}),
                        "controls": default["controls"], "extras": default["extras"]}
            _, preview = app.run(defs=settings)
            plan = preview["study"]
            self.assertEqual(plan.methods, ("gde3",))
            self.assertEqual((plan.population, plan.budgets, plan.seeds), (32, (32, 96), (11, 12)))
            self.assertEqual(plan.evaluations, 192)
            problem = plan.problem
            self.assertEqual(problem.space.reference, "comparator")
            self.assertEqual([p.load_ohm for p in problem.plants], [6.5, 8])
            for plant in problem.plants:
                self.assertEqual((plant.inductance_h, plant.capacitance_f, plant.delay_s), (24e-6, 470e-9, 120e-9))
            self.assertEqual(problem.requirements.idle_frequency_range_hz, (350e3, 650e3))
            self.assertEqual(problem.requirements.stability_duty_range, (.12, .88))
            self.assertEqual(problem.requirements.max_spectral_radius, .96)
            self.assertEqual((problem.measurements.thd_target_db, problem.measurements.imd_target_db), (-105, -112))
            shown, expanded = app.run(defs={**settings, "show_advanced": SimpleNamespace(value=True)})
            self.assertEqual(expanded["study"], plan)
            self.assertTrue(any("Operating limits" in getattr(o, "text", "") for o in shown))
            for invalid, hint in (({"loads": "4,4"}, "Loads"), ({"budgets": "16,32"}, "32, 64"),
                                  ({"seeds": "11,"}, "Seeds"), ({"switching": 3}, "Switching tests")):
                errors, rejected = app.run(defs={**settings, "basic": SimpleNamespace(value=basic | invalid)})
                self.assertTrue(any(hint in getattr(o, "text", "") for o in errors))
                self.assertNotIn("study", rejected)
                self.assertNotIn("start", rejected)
            start.assert_not_called()

    def test_explicit_actions_and_read_only_exploration(self):
        from socd.opt.workbench import app

        def controls(**values):
            return {key: SimpleNamespace(value=value) for key, value in values.items()}

        with TemporaryDirectory() as tmp, chdir(tmp):
            with patch.object(Study, "run", side_effect=AssertionError("implicit search")):
                _, preview = app.run()
                self.assertIn("study", preview)
                self.assertNotIn("created", preview)
            actions = controls(start=True, overwrite=False, confirmation="")
            with patch("marimo.status.progress_bar") as bar:
                bar.return_value.__enter__.return_value.current = 0
                _, saved = app.run(defs=actions)
            updates = bar.return_value.__enter__.return_value.update.call_args_list
            for phase in ("screen", "adaptive", "switching"):
                self.assertTrue(any(f": {phase} " in call.kwargs["subtitle"] for call in updates))
            run = saved["created"]
            self.assertEqual(run.status()["state"], "complete")
            with patch.object(Problem, "evaluate", side_effect=AssertionError("implicit evaluation")):
                _, fresh = app.run()
                self.assertEqual(fresh["path"].name, "trial-02")
                existing = controls(source="Saved runs", tab="Configure", directory="unused")
                _, cancelled = app.run(defs={**existing, **controls(start=False, overwrite=True, confirmation="wrong")})
                self.assertEqual(cancelled["path"], run.path)
                self.assertNotIn("created", cancelled)
                monitor = controls(tab="Monitor", directory=str(run.path), source="New or custom path")
                _, resumed = app.run(defs={**monitor, **controls(resume=True, refresh=False)})
                self.assertEqual(resumed["progress"], run.status())
                running = {**run.status(), "state": "running", "evaluations": 32}
                with patch.object(Run, "status", return_value=running), patch.object(Run, "resume") as resume:
                    with patch("marimo.status.progress_bar") as bar:
                        _, live = app.run(defs=monitor)
                    self.assertEqual(bar.call_args.kwargs["total"], running["total"])
                    bar.return_value.__enter__.return_value.update.assert_called_once_with(increment=32)
                    self.assertEqual(live["progress"]["evaluations"], 32)
                    resume.assert_not_called()
                analyze = controls(tab="Analyze", directory=str(run.path), source="New or custom path")
                _, viewed = app.run(defs=analyze)
                self.assertTrue(viewed["front"])
                selected = run.finalists()[0].id
                analyze.update(controls(designs=[{"id": selected}]), front=viewed["front"], x=viewed["x"], y=viewed["y"])
                _, inspected = app.run(defs=analyze)
                self.assertEqual(inspected["design"].id, selected)
            analyze.update(controls(check=True, load=6), design=inspected["design"])
            with patch.object(Problem, "evaluate", autospec=True, side_effect=Problem.evaluate) as evaluate:
                app.run(defs=analyze)
            evaluate.assert_called_once()
            self.assertEqual(evaluate.call_args.args[0].plants[0].load_ohm, 6)
            _, replaced = app.run(defs={**existing, **controls(start=False, overwrite=True, confirmation=run.path.name)})
            self.assertEqual(replaced["created"].status()["state"], "complete")
            self.assertEqual(len(list((run.path.parent / ".replaced").iterdir())), 1)
