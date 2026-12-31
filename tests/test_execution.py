import os
import unittest
from functools import partial
from threading import Event
from unittest.mock import patch

import numpy as np
from reference_loops import branch

from socd.analysis import measure_thd
from socd.execution import Batch, Scheduler
from socd.execution.calibration import Plan, _split
from socd.execution.scheduler import _execute
from socd.sim import Analytic, Loop, State, Status, Switching, Tone, _cpu


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        self.loop = Loop.from_zpk([], [-1e5], 1e5, delay=1e-6)
        self.amp = Loop.from_ports([[-1e5]], [[1e5, 0]], [[1], [1]], [[0, -1], [0, 0]], delay=1e-6)

    def test_single_device_preserves_failures_and_settings(self):
        queue = Scheduler(["cpu"], cpu_threads=1)
        engine = Switching(max_events=3)
        scores = queue.calibrate(engine, [self.loop], duration=0.0002, repeats=1)
        self.assertGreater(scores[Plan(((1,),))], 0)
        out = queue.run(engine, [self.loop], duration=0.0002)
        self.assertIs(out[0].status, Status.EVENT_LIMIT)
        self.assertEqual(len(out[0].comparator_times_s), 3)
        with self.assertRaises(ValueError):
            queue.run(engine, [self.loop], duration=0.0002, initial=[])

    def test_concurrent_queues_and_errors(self):
        groups = [(0, [3, 0, 1]), (0, [2, 4])]
        plan = Plan(_split([3, 2], np.array([[1, 2], [1, 1]])))
        self.assertEqual(plan.counts, ((1, 2), (1, 1)))
        (rows,) = _execute(groups, plan, lambda device, k, q: [(device, i) for i in q])
        self.assertEqual(rows, [(1, 0), (1, 1), (0, 2), (0, 3), (1, 4)])
        with self.assertRaises(ArithmeticError):
            _execute(groups, plan, lambda device, k, q: [1 / device for _ in q])

    def test_idle_device_takes_unstarted_batch_once(self):
        stolen = Event()
        calls = []

        def work(device, batch, ids):
            calls.append((device, batch))
            if batch == 0:
                self.assertTrue(stolen.wait(5))
            if batch == 2:
                stolen.set()
            return [(device, j) for j in ids]

        groups = [(0, [0]), (1, [0]), (2, [1, 0])]
        plan = Plan(((1, 0), (0, 1), (2, 0)), "steal")
        rows = _execute(groups, plan, work)
        self.assertCountEqual(calls, [(0, 0), (1, 1), (1, 2)])
        self.assertEqual(rows, [[(0, 0)], [(1, 0)], [(1, 0), (1, 1)]])

    def test_sequential_plan_waits_for_all_devices(self):
        done = set()

        def work(device, batch, ids):
            if batch == 0:
                done.add(device)
            else:
                self.assertEqual(done, {0, 1})
            return [(batch, j) for j in ids]

        groups = [(0, [1, 0]), (1, [0, 1])]
        plan = Plan(((1, 1), (2, 0)), "sequential")
        self.assertEqual(_execute(groups, plan, work), [[(0, 0), (0, 1)], [(1, 0), (1, 1)]])

    def test_joint_profiles_and_order(self):
        scheduler = Scheduler(["cpu", "cuda:0"])
        loops = [self.amp, self.loop] * 3
        scan = Batch(
            Analytic(), loops, duty=[0.4, 0.5], analyze=lambda rows: [row[1][0].state.loop for row in rows]
        )
        transient = Batch(
            Switching(max_events=3),
            loops,
            duration=0.001,
            tones_by_row=((Tone(1000 + i, 0.01),) for i in range(6)),
        )
        jobs = [scan, transient]
        with (
            patch("socd.sim.switching.backend", return_value=_cpu),
            patch("socd.sim.analytic.backend", return_value=_cpu),
        ):
            scheduler.calibrate(Analytic(), loops, duty=[0.4, 0.5], analyze=scan.analyze, repeats=1)
            with self.assertRaisesRegex(ValueError, "calibrate"):
                scheduler.run_mixed(jobs)
            scores = scheduler.calibrate_mixed(jobs, repeats=1)
            self.assertIn(Plan(((3, 0), (3, 0), (0, 3), (0, 3))), scores)
            self.assertIn(Plan(((0, 3), (0, 3), (3, 0), (3, 0))), scores)
            self.assertEqual({p.policy for p in scores}, {"static", "steal", "sequential"})
            scanned, switched = scheduler.run_mixed(jobs)
            self.assertEqual(scanned, loops)
            self.assertEqual(
                [r.initial_state.tones[0].frequency_hz for r in switched], list(range(1000, 1006))
            )
            self.assertTrue(all(r.status == Status.EVENT_LIMIT for r in switched))
            with self.assertRaisesRegex(ValueError, "calibrate"):
                scheduler.run_mixed(jobs[::-1])
        with self.assertRaises(ValueError):
            scheduler.run_mixed([])

    def test_profiles_and_independent_excitation_order(self):
        scheduler = Scheduler(["cpu", "cuda:0"])
        seeds = [State(self.amp, np.zeros(1), tones=(Tone(f, 0.03),)) for f in (3000, 1000, 2000, 4000)]
        options = {"duration": 0.003, "initial": seeds}
        loops = [self.amp] * 4
        engine = Switching()
        with self.assertRaises(ValueError):
            scheduler.run(engine, loops, **options)
        # Exercise mixed partitioning even on hosts with no GPU.
        with patch("socd.sim.switching.backend", return_value=_cpu):
            scores = scheduler.calibrate(engine, loops, repeats=1, **options)
            self.assertIn(Plan(((4, 0),)), scores)
            self.assertIn(Plan(((0, 4),)), scores)
            rows = scheduler.run(engine, loops, **options)
            self.assertEqual([r.initial_state.tones for r in rows], [s.tones for s in seeds])
            with self.assertRaises(ValueError):
                scheduler.run(engine, loops, initial=seeds, duration=0.002)
        for devices in ([], ["cuda:0", "cuda"], ["cuda:-1"], ["other"]):
            with self.assertRaises(ValueError):
                Scheduler(devices)

    @unittest.skipUnless(os.getenv("SOCD_TEST_CUDA") == "1", "requires CUDA hardware")
    def test_hardware_calibration_then_ordered_analysis(self):
        scheduler = Scheduler(["cpu", "cuda:0"], cpu_threads=2)
        loops = [self.amp, self.loop] * 8
        for engine, kwargs in (
            (Analytic(), {"duty": [0.4, 0.5]}),
            (
                Switching(),
                {
                    "duration": 0.003,
                    "tones_by_row": [(Tone(1e3 * (i % 3 + 1), 0.1),) for i in range(len(loops))],
                    "analyze": partial(
                        measure_thd,
                        branch=[branch(self.amp), branch(self.loop)],
                        start_s=0.001,
                        signal="bridge",
                    ),
                },
            ),
        ):
            scores = scheduler.calibrate(engine, loops, repeats=1, **kwargs)
            self.assertGreaterEqual(len(scores), 2)
            actual = scheduler.run(engine, loops, **kwargs)
            reference = Scheduler(["cpu"]).run(engine, loops, **kwargs)
            for loop, r, ref in zip(loops, actual, reference, strict=True):
                if isinstance(engine, Analytic):
                    self.assertIs(r[0][0].state.loop, loop)
                    self.assertAlmostEqual(r[1][0].frequency_hz, ref[1][0].frequency_hz, delta=1e-5)
                else:
                    self.assertTrue(r.valid)
                    np.testing.assert_array_equal(r.frequencies_hz, ref.frequencies_hz)
                    np.testing.assert_allclose(r.amplitudes, ref.amplitudes, atol=1e-10)

    @unittest.skipUnless(os.getenv("SOCD_TEST_CUDA") == "1", "requires CUDA hardware")
    def test_mixed_hardware_matches_cpu(self):
        loops = [self.loop, self.amp] * 4
        jobs = [
            Batch(
                Analytic(),
                loops,
                duty=[0.4, 0.5],
                analyze=lambda rows: [row[1][0].frequency_hz for row in rows],
            ),
            Batch(
                Switching(),
                loops,
                duration=0.003,
                tones_by_row=[(Tone(1000, 0.02 * (i + 1)),) for i in range(len(loops))],
                analyze=partial(
                    measure_thd, branch=[branch(self.amp), branch(self.loop)], start_s=0.001, signal="bridge"
                ),
            ),
        ]
        scheduler = Scheduler(["cpu", "cuda:0"])
        scheduler.calibrate_mixed(jobs, repeats=1)
        hz, scores = scheduler.run_mixed(jobs)
        ref_hz, ref_scores = Scheduler(["cpu"]).run_mixed(jobs)
        np.testing.assert_allclose(hz, ref_hz, rtol=1e-10)
        for actual, ref in zip(scores, ref_scores, strict=True):
            self.assertTrue(actual.valid)
            np.testing.assert_allclose(actual.amplitudes, ref.amplitudes, atol=1e-10)
