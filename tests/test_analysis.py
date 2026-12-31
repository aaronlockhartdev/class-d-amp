import unittest

import numpy as np
from reference_loops import NCORE, branch, fixture_loop, reconstructed

from socd.analysis import Branch, ModeStatus, check_mode, measure_thd
from socd.sim import Analytic, Loop, Status, Switching, Tone


class ModeTests(unittest.TestCase):
    def test_competing_mode_and_transition(self):
        loop = fixture_loop(*reconstructed(NCORE))
        high = branch(loop, above_hz=200e3)
        idle = Switching().run(loop, 0.0005)
        good = check_mode(idle, high, start_s=0.0002)
        self.assertTrue(good.on_branch)
        self.assertIs(good.status, ModeStatus.ON_BRANCH)
        self.assertLess(good.max_deviation, 0.01)
        release = Switching().run(loop, 0.002, drive=[(0, 0), (0.0005, 2), (0.001, 0)])
        self.assertIs(release.status, Status.OK)
        self.assertIs(check_mode(release, high).status, ModeStatus.MIXED)
        low = check_mode(release, high, start_s=0.0015)
        self.assertFalse(low.on_branch)
        self.assertIs(low.status, ModeStatus.OFF_BRANCH)
        self.assertEqual(low.cycles, low.off_branch_cycles)
        self.assertGreater(low.max_deviation, 0.9)
        self.assertAlmostEqual(low.median_frequency_hz, 25585, delta=100)
        # The same record is on the other branch of the same circuit.
        rows = Analytic().solve(loop, np.linspace(0.4, 0.6, 5))
        other = Branch(row[0] for row in rows)
        self.assertTrue(check_mode(release, other, start_s=0.0015).on_branch)

    def test_deviation_uses_the_duty_of_each_cycle(self):
        # The carrier drops by over a tenth, exactly as the branch predicts.
        loop = Loop.from_zpk([], [-2e6, -1e6], 2e12, delay=300e-9)
        expected = branch(loop)
        trace = Switching().run(loop, 0.004, initial=expected.idle, tones=[Tone(1000, 0.7)])
        hz = trace.frequency_hz
        self.assertGreater(1 - hz.min() / hz.max(), 0.1)
        self.assertTrue(check_mode(trace, expected, start_s=0.001, mode_rtol=0.01).on_branch)
        # A sweep that is too narrow is not a wrong mode.
        narrow = branch(loop, np.linspace(0.45, 0.55, 5))
        check = check_mode(trace, narrow, start_s=0.001, mode_rtol=0.01)
        self.assertIs(check.status, ModeStatus.DUTY_RANGE)
        self.assertGreater(check.out_of_range_cycles, 0)
        self.assertEqual(check.off_branch_cycles, 0)
        self.assertEqual(measure_thd(trace, narrow, start_s=0.002, signal="bridge").reason, "duty_range")

    def test_branches_are_matched_by_circuit(self):
        loops = [Loop.from_zpk([], [-a], a, delay=1e-6) for a in (1e5, 4e5)]
        branches = [branch(loop) for loop in loops]
        traces = Switching().run([loops[1], loops[0], loops[1]], 0.0002)
        self.assertTrue(check_mode(traces, branches).on_branch.all())
        self.assertTrue(check_mode(traces[1:], branches[::-1]).on_branch.all())
        for bad in (branches[0], [branches[0], branches[0]]):
            with self.assertRaises(ValueError):
                check_mode(traces, bad)
        with self.assertRaises(TypeError):
            check_mode(traces, (2e5, 3e5))

    def test_branch_validation(self):
        loops = [Loop.from_zpk([], [-1e5], 1e5, delay=1e-6) for _ in range(2)]
        cycles, other = ([c for (c,) in Analytic().solve(m, np.linspace(0.3, 0.7, 5))] for m in loops)
        self.assertEqual(Branch(cycles).idle.duty, 0.5)
        untested = Analytic(stability=False).solve(loops[0], np.linspace(0.3, 0.7, 5))
        for bad in (cycles[:3], cycles[::-1], [*cycles[:4], other[4]], [c for (c,) in untested]):
            with self.assertRaises(ValueError):
                Branch(bad)
        with self.assertRaises(TypeError):
            Branch(Analytic().solve(loops[0], np.linspace(0.3, 0.7, 5)))

    def test_unusable_window_is_not_a_mode(self):
        loop = Loop.from_zpk([], [-1e5], 1e5, delay=1e-6)
        expected = branch(loop)
        for trace in (Switching().run(loop, 5e-6), Switching().run(loop, 0.001, drive=2)):
            self.assertIs(check_mode(trace, expected).status, ModeStatus.INSUFFICIENT)
        stopped = Switching().run(loop, 0.001, drive=[(0, 0), (0.0009, 2)])
        self.assertIs(check_mode(stopped, expected).status, ModeStatus.MIXED)
        partial = Switching(max_events=20).run(loop, 0.001)
        self.assertIs(check_mode(partial, expected).status, ModeStatus.INCOMPLETE)
        for args in (
            {"start_s": -1},
            {"start_s": 0.001},
            {"min_cycles": 0},
            {"mode_rtol": 0},
            {"mode_rtol": 1},
        ):
            with self.assertRaises(ValueError):
                check_mode(stopped, expected, **args)
