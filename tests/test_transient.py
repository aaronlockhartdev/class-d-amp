import unittest
from dataclasses import replace

import numpy as np
from reference_loops import (
    AES_FIRST,
    AES_SECOND,
    NCORE,
    figure2,
    fixture_loop,
    reconstructed,
)

from socd.sim import Analytic, Loop, Status, Switching, Tone

run = Switching().run

RC = fixture_loop([1], [1, 10e-6], 1e-6)


class TransientTests(unittest.TestCase):
    def test_single_pole_timing_and_sampling(self):
        result = run(RC, 40e-6)
        self.assertIs(result.status, Status.OK)
        half = 1e-6 + 10e-6 * np.log(2 - np.exp(-0.1))
        times = np.arange(0, 40e-6, half)
        np.testing.assert_allclose(result.comparator_times_s, times, rtol=1e-10)
        np.testing.assert_allclose(
            result.switching_times_s, (times + 1e-6)[times + 1e-6 <= 40e-6], rtol=1e-10
        )
        np.testing.assert_allclose(result.periods_s, 2 * half, rtol=1e-10)
        np.testing.assert_allclose(result.duty, 0.5, atol=1e-10)
        wave = result.sample(2e6)
        np.testing.assert_array_equal(wave.bridge[:4], [1, 1, -1, -1])
        np.testing.assert_allclose(wave.feedback[:3], 1 - np.exp(-wave.time_s[:3] / 1e-5), atol=1e-15)
        self.assertAlmostEqual(wave.feedback[3], -1 + (2 - np.exp(-0.1)) * np.exp(-0.05))
        self.assertEqual(run(RC, 0.01, drive=1.0).switching_times_s.size, 0)

    def test_hidden_pulse_between_equal_endpoint_signs(self):
        # A damped step overshoots 1.5 and comes back before either delayed switch.
        loop = fixture_loop([1], [1, 0.2, 1], 10.0)
        trace = run(loop, 6.28, drive=1.5)
        self.assertIs(trace.status, Status.OK)
        self.assertFalse(trace.switching_times_s.size)
        t = trace.comparator_times_s
        self.assertEqual(len(t), 2)
        w = np.sqrt(0.99)
        np.testing.assert_allclose(
            1 - np.exp(-0.1 * t) * (np.cos(w * t) + 0.1 / w * np.sin(w * t)), 1.5, atol=1e-13
        )
        self.assertLess(t[0], np.pi / w)
        self.assertGreater(t[1], np.pi / w)
        np.testing.assert_allclose(trace.final_state.pending_s, t + 10 - 6.28)

    def test_grazing_peak_is_not_a_resolved_pulse(self):
        loop = fixture_loop([1], [1, 0.2, 1], 10.0)
        peak = 1 + np.exp(-0.1 * np.pi / np.sqrt(0.99))
        tangent = run(loop, 6.28, drive=peak)
        self.assertIs(tangent.status, Status.UNRESOLVED)
        self.assertFalse(tangent.comparator_times_s.size)
        nearby = run(loop, 6.28, drive=peak - 1e-9)
        self.assertIs(nearby.status, Status.OK)
        self.assertEqual(nearby.comparator_times_s.size, 2)

    def test_queued_steps_restart_and_polarity(self):
        steps = np.array([(0, 2), (1e-6, -2), (1.1e-6, 2), (1.2e-6, -2), (2e-6, 2)])
        trace = run(RC, 10e-6, drive=steps)
        self.assertIs(trace.status, Status.OK)
        np.testing.assert_array_equal(trace.comparator_times_s, steps[1:, 0])
        np.testing.assert_array_equal(trace.switching_times_s, steps[1:, 0] + 1e-6)
        np.testing.assert_array_equal(trace.switching_levels, [-1, 1, -1, 1])
        np.testing.assert_array_equal(trace.sample(1e6).threshold[:3], [2, -2, 2])
        first = run(RC, 2e-6, drive=steps)
        self.assertEqual(len(first.final_state.pending_s), 3)
        resumed = run(RC, 8e-6, initial=first.final_state)
        np.testing.assert_allclose(resumed.switching_times_s + 2e-6, trace.switching_times_s[1:])
        np.testing.assert_allclose(resumed.final_state.x, trace.final_state.x, atol=1e-14)
        inverted = run(RC, 10e-6, drive=steps * [1, -1], initial_bridge=-1)
        np.testing.assert_array_equal(inverted.switching_times_s, trace.switching_times_s)
        np.testing.assert_array_equal(inverted.switching_levels, -trace.switching_levels)
        np.testing.assert_allclose(inverted.final_state.x, -trace.final_state.x)

    def test_startup_and_periodic_start(self):
        num, den = figure2(4)
        for delay, frequency in [(150e-9, 466264), (160e-9, 449370)]:
            loop = fixture_loop(num.coef, den.coef, delay)
            trace = run(loop, 0.001)
            self.assertIs(trace.status, Status.OK)
            self.assertAlmostEqual(trace.frequency_hz[-1], frequency, delta=1.0)
            (point,) = Analytic().solve(loop, 0.3)
            trace = run(loop, 20e-6, initial=point)
            self.assertIs(trace.status, Status.OK)
            np.testing.assert_allclose(trace.frequency_hz, point.frequency_hz, rtol=1e-8)
            np.testing.assert_allclose(trace.duty, 0.3, atol=1e-9)
            self.assertAlmostEqual(trace.initial_state.drive, point.dc_input - 0.4 * num(0) / den(0))
        for params in (AES_FIRST, AES_SECOND):
            loop = fixture_loop(*reconstructed(params))
            trace = run(loop, 0.001)
            self.assertIs(trace.status, Status.OK)
            (point,) = Analytic().solve(loop)
            np.testing.assert_allclose(trace.frequency_hz[-10:], point.frequency_hz, rtol=1e-6)

    def test_equal_input_at_a_cycle_boundary_keeps_the_edge(self):
        # Rounding of the idle threshold or of sin(pi) is not a changed input.
        loop = Loop.from_zpk([], [-1e5], 1e5, delay=1e-6)
        (idle,) = Analytic().solve(loop)
        self.assertEqual(idle.state.drive, 0.0)
        for k in range(-6, 7):
            seed = replace(idle, frequency_hz=idle.frequency_hz * (1 + k * 1e-15))
            for args in ({"drive": [(0, 0), (0.0005, 0.1)]}, {"tones": [Tone(1000, 0.1, np.pi)]}):
                trace = run(loop, 0.001, initial=seed, **args)
                self.assertIs(trace.status, Status.OK)
                self.assertGreater(np.diff(trace.comparator_times_s).min(), 1e-7)

    def test_ncore_overload_release(self):
        loop = fixture_loop(*reconstructed(NCORE))
        r = run(loop, 0.002, drive=[(0, 0), (0.0005, 2.0), (0.001, 0)])
        self.assertIs(r.status, Status.OK)
        self.assertFalse(np.any((r.switching_times_s > 0.000501) & (r.switching_times_s < 0.001)))
        np.testing.assert_allclose(r.frequency_hz[200:220], 496146, rtol=1e-5)
        np.testing.assert_allclose(r.frequency_hz[-5:], 25585, rtol=1e-5)

    def test_limits_and_validation(self):
        limited = Switching(max_events=4).run(RC, 1e-3)
        self.assertIs(limited.status, Status.EVENT_LIMIT)
        self.assertEqual(limited.comparator_times_s.size, 4)
        self.assertLess(limited.duration_s, 1e-3)
        chatter = run(fixture_loop([1], [1, 1]), 1.0)
        self.assertIs(chatter.status, Status.UNRESOLVED)
        for args in (
            {"duration": -1},
            {"drive": [(0.1, 0)]},
            {"drive": [(0, 0), (0, 1)]},
            {"drive": np.inf},
            {"initial_bridge": 0},
            {"initial": replace(limited.final_state, pending_s=np.array([2e-6]))},
            {"initial": replace(limited.final_state, loop=Loop.from_state_space([[-1]], [1], [1]))},
        ):
            with self.assertRaises(ValueError):
                run(RC, **{"duration": 1e-5, **args})
        with self.assertRaises(ValueError):
            limited.sample(0)
        for kw in ({"time_tol_s": 0}, {"max_events": 0}, {"max_windows": -1}):
            with self.assertRaises(ValueError):
                Switching(**kw)

    def test_timing_resolution_and_budget(self):
        loop = fixture_loop(*reconstructed(AES_FIRST))
        traces = [Switching(time_tol_s=t).run(loop, 0.0001) for t in [1e-12, 1e-15]]
        np.testing.assert_allclose(traces[0].switching_times_s, traces[1].switching_times_s, atol=1e-11)
        self.assertIs(Switching(max_windows=1).run(loop, 0.0001).status, Status.UNRESOLVED)
