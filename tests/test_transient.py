import unittest
from dataclasses import replace

import numpy as np

from experiments.reference_loops import (
    AES_FIRST,
    AES_SECOND,
    NCORE,
    figure2,
    fixture_loop,
    reconstructed,
)
from socd.sim import SolverOptions, TransientStatus

RC = fixture_loop([1], [1, 10e-6], 1e-6)


class TransientTests(unittest.TestCase):
    def test_single_pole_timing_and_sampling(self):
        result = RC.transient(40e-6)
        self.assertIs(result.status, TransientStatus.OK)
        half = 1e-6 + 10e-6 * np.log(2 - np.exp(-.1))
        times = np.arange(0, 40e-6, half)
        np.testing.assert_allclose(result.comparator_times_s, times, rtol=1e-10)
        np.testing.assert_allclose(result.switching_times_s, (times + 1e-6)[times + 1e-6 <= 40e-6], rtol=1e-10)
        np.testing.assert_allclose(result.periods_s, 2 * half, rtol=1e-10)
        np.testing.assert_allclose(result.duty, .5, atol=1e-10)
        wave = result.sample(2e6)
        np.testing.assert_array_equal(wave.bridge[:4], [1, 1, -1, -1])
        np.testing.assert_allclose(wave.feedback[:3], 1 - np.exp(-wave.time_s[:3] / 1e-5), atol=1e-15)
        self.assertAlmostEqual(wave.feedback[3], -1 + (2 - np.exp(-.1)) * np.exp(-.05))
        self.assertEqual(RC.transient(.01, threshold=1.).switching_times_s.size, 0)

    def test_hidden_pulse_between_equal_endpoint_signs(self):
        # A damped step overshoots 1.5 and comes back before either delayed switch.
        loop = fixture_loop([1], [1, .2, 1], 10.)
        trace = loop.transient(6.28, threshold=1.5)
        self.assertIs(trace.status, TransientStatus.OK)
        self.assertFalse(trace.switching_times_s.size)
        t = trace.comparator_times_s
        self.assertEqual(len(t), 2)
        w = np.sqrt(.99)
        np.testing.assert_allclose(1 - np.exp(-.1*t) * (np.cos(w*t) + .1/w*np.sin(w*t)), 1.5, atol=1e-13)
        self.assertLess(t[0], np.pi / w)
        self.assertGreater(t[1], np.pi / w)
        np.testing.assert_allclose(trace.final_state.pending_s, t + 10 - 6.28)

    def test_grazing_peak_is_not_a_resolved_pulse(self):
        loop = fixture_loop([1], [1, .2, 1], 10.)
        peak = 1 + np.exp(-.1 * np.pi / np.sqrt(.99))
        tangent = loop.transient(6.28, threshold=peak)
        self.assertIs(tangent.status, TransientStatus.UNRESOLVED)
        self.assertFalse(tangent.comparator_times_s.size)
        nearby = loop.transient(6.28, threshold=peak - 1e-9)
        self.assertIs(nearby.status, TransientStatus.OK)
        self.assertEqual(nearby.comparator_times_s.size, 2)

    def test_queued_steps_restart_and_polarity(self):
        steps = np.array([(0, 2), (1e-6, -2), (1.1e-6, 2), (1.2e-6, -2), (2e-6, 2)])
        trace = RC.transient(10e-6, threshold=steps)
        self.assertIs(trace.status, TransientStatus.OK)
        np.testing.assert_array_equal(trace.comparator_times_s, steps[1:, 0])
        np.testing.assert_array_equal(trace.switching_times_s, steps[1:, 0] + 1e-6)
        np.testing.assert_array_equal(trace.switching_levels, [-1, 1, -1, 1])
        np.testing.assert_array_equal(trace.sample(1e6).threshold[:3], [2, -2, 2])
        first = RC.transient(2e-6, threshold=steps)
        self.assertEqual(len(first.final_state.pending_s), 3)
        resumed = RC.transient(8e-6, initial=first.final_state)
        np.testing.assert_allclose(resumed.switching_times_s + 2e-6, trace.switching_times_s[1:])
        np.testing.assert_allclose(resumed.final_state.x, trace.final_state.x, atol=1e-14)
        inverted = RC.transient(10e-6, threshold=steps * [1, -1], initial_bridge=-1)
        np.testing.assert_array_equal(inverted.switching_times_s, trace.switching_times_s)
        np.testing.assert_array_equal(inverted.switching_levels, -trace.switching_levels)
        np.testing.assert_allclose(inverted.final_state.x, -trace.final_state.x)

    def test_startup_and_batch_match_periodic_solutions(self):
        num, den = figure2(4)
        batch = fixture_loop(num.coef, den.coef, [150e-9, 160e-9])
        runs = batch.transient(1e-3)
        np.testing.assert_allclose([r.frequency_hz[-1] for r in runs], [466264, 449370], atol=1.)
        branches = batch.solve(.3).branches
        for br, r in zip(branches, batch.transient(20e-6, initial=branches), strict=True):
            self.assertIs(r.status, TransientStatus.OK)
            np.testing.assert_allclose(r.frequency_hz, br.refined_frequency_hz.item(), rtol=1e-8)
            np.testing.assert_allclose(r.duty, .3, atol=1e-9)
            # The threshold is in G polarity, not the comparator's inverted polarity.
            self.assertAlmostEqual(r.initial_state.threshold, br.dc_input.item() - .4*num(0)/den(0), delta=1e-8)
        for params in (AES_FIRST, AES_SECOND):
            loop = fixture_loop(*reconstructed(params))
            trace = loop.transient(1e-3)
            self.assertIs(trace.status, TransientStatus.OK)
            np.testing.assert_allclose(trace.frequency_hz[-10:], loop.solve().branches[0].frequency_hz.item(), rtol=1e-6)

    def test_ncore_overload_release(self):
        loop = fixture_loop(*reconstructed(NCORE))
        r = loop.transient(.002, threshold=[(0, 0), (.0005, 2.), (.001, 0)])
        self.assertIs(r.status, TransientStatus.OK)
        self.assertFalse(np.any((r.switching_times_s > .000501) & (r.switching_times_s < .001)))
        np.testing.assert_allclose(r.frequency_hz[200:220], 496146, rtol=1e-5)
        np.testing.assert_allclose(r.frequency_hz[-5:], 25585, rtol=1e-5)

    def test_ncore_free_cycles_and_floquet_multipliers(self):
        loop = fixture_loop(*reconstructed(NCORE))
        branches = loop.solve([.3, .5]).branches
        self.assertEqual(len(branches), 3)
        for br in branches:
            for j, duty in enumerate(br.duties):
                period = 1 / br.refined_frequency_hz[j]
                r = loop.transient(3.4 * period, initial=(br, j))
                self.assertIs(r.status, TransientStatus.OK)
                self.assertEqual(len(r.periods_s), 3)
                np.testing.assert_allclose(r.periods_s, period, rtol=1e-7)
                np.testing.assert_allclose(r.duty, duty, atol=1e-7)
                # Perturb mid-pulse with no pending switches. A fixed-time return
                # includes the neutral time-shift eigenvalue, unlike the section map.
                seed = loop.transient(.5 * duty * period, initial=(br, j)).final_state
                self.assertFalse(seed.pending_s.size)
                measured = free_multipliers(loop, seed, period, r.poles)
                for expected in np.r_[br.multipliers[j], 1.]:
                    self.assertLess(np.min(abs(measured - expected)), 5e-5)

    def test_limits_and_validation(self):
        limited = RC.transient(1e-3, max_events=4)
        self.assertIs(limited.status, TransientStatus.EVENT_LIMIT)
        self.assertEqual(limited.comparator_times_s.size, 4)
        self.assertLess(limited.duration_s, 1e-3)
        chatter = fixture_loop([1], [1, 1]).transient(1.)
        self.assertIs(chatter.status, TransientStatus.UNRESOLVED)
        loop = fixture_loop([1], [1, 6e-6, 11e-12, 6e-18])
        br, = loop.solve().branches
        self.assertIs(loop.transient(1e-4, initial=br).status, TransientStatus.OK)
        for args in (
            {"duration": -1}, {"threshold": [(.1, 0)]}, {"threshold": [(0, 0), (0, 1)]},
            {"threshold": np.inf}, {"max_events": 0}, {"initial_bridge": 0}, {"time_tol_s": 0},
            {"initial": RC.solve([.3, .5]).branches[0]}, {"options": SolverOptions(backend="cuda")},
            {"initial": replace(limited.final_state, pending_s=np.array([2e-6]))},
        ):
            with self.assertRaises(ValueError):
                RC.transient(**{"duration": 1e-5, **args})
        with self.assertRaises(ValueError):
            limited.sample(0)


def free_multipliers(loop, state, period, poles):
    # Real coordinates for each real pole and each conjugate pair.
    basis = []
    for pole in poles:
        v = (poles == pole).astype(complex)
        if pole.imag == 0:
            basis.append(v)
        elif pole.imag > 0:
            w = poles == pole.conjugate()
            basis.extend([v + w, 1j * (v - w)])
    basis = np.eye(state.x.size) if np.isrealobj(state.x) else np.array(basis)

    def cycle(dx):
        result = loop.transient(period, initial=replace(state, x=state.x + dx))
        if result.status != TransientStatus.OK or len(result.switching_times_s) != 2:
            raise AssertionError("perturbed cycle did not complete")
        return result.final_state.x

    eps = 1e-7
    delta = np.array([(cycle(eps*v) - cycle(-eps*v)) / (2*eps) for v in basis])
    return np.linalg.eigvals(np.linalg.solve(basis.T, delta.T).real)
