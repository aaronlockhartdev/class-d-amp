import unittest
from dataclasses import replace

import numpy as np
from reference_loops import NCORE, reconstructed
from test_transient import free_multipliers

from socd import Loop, Outcome, TransientStatus


class OperatingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loop = Loop(*reconstructed(NCORE))
        cls.idle = cls.loop.solve(input_voltage=0.)

    def test_ncore_idle_and_overload(self):
        r = self.idle
        self.assertFalse(r.unresolved)
        self.assertEqual([p.stable for p in r.points], [True, False, True])
        np.testing.assert_allclose([p.frequency_hz for p in r.points], [25585, 68210, 496146], atol=1.)
        np.testing.assert_allclose([p.duty for p in r.points], .5)
        startup = self.loop.transient(.002)
        release = self.loop.transient(.002, input_voltage=[(0, 0), (.0005, 2), (.001, 0)])
        for run, i, expected in ((startup, 2, Outcome.TARGET), (release, 0, Outcome.COMPETING)):
            match = r.classify(run, target_frequency_hz=500e3)
            self.assertIs(match.outcome, expected)
            self.assertIs(match.point, r.points[i])

    def test_one_input_different_duties(self):
        r = self.loop.solve(input_voltage=.1)
        self.assertFalse(r.unresolved)
        np.testing.assert_allclose([p.duty for p in r.points], [.523319, .549641, .549895], atol=1e-6)
        for result in (self.idle, r):
            for p in result.points:
                if not p.stable:
                    continue
                run = self.loop.transient(9 / p.frequency_hz, initial=p)
                self.assertEqual(run.status, TransientStatus.OK)
                np.testing.assert_allclose(run.duty, p.duty, atol=1e-9)
                self.assertIs(result.classify(run, target_frequency_hz=500e3).point, p)

    def test_opposite_perturbations_of_unstable_orbit(self):
        middle = self.idle.points[1]
        state = self.loop.transient(.25 / middle.frequency_hz, initial=middle).final_state
        for dx, expected in [(-1e-7, Outcome.COMPETING), (1e-7, Outcome.TARGET)]:
            run = self.loop.transient(.002, initial=replace(state, x=state.x + dx))
            self.assertAlmostEqual(run.frequency_hz[0] / middle.frequency_hz, 1., delta=.001)
            self.assertIs(self.idle.classify(run, target_frequency_hz=5e5).outcome, expected)

    def test_integrator_mean_and_period(self):
        # x' = 1e6 (u - r). A change at the comparator alone cannot change its mean.
        loop = Loop.from_state_space([[0]], [1e6], [1], -1, input_B=[-1e6])
        for v in (-.5, 0., .5):
            result = loop.solve(input_voltage=v)
            point, = result.points
            self.assertTrue(point.stable)
            self.assertAlmostEqual(point.duty, (1 + v) / 2)
            self.assertAlmostEqual(point.frequency_hz, 250e3 * (1 - v*v), delta=1e-5)
            trace = loop.transient(100e-6, input_voltage=v)
            np.testing.assert_allclose(trace.duty, point.duty, atol=1e-10)
            self.assertIs(result.classify(trace, target_frequency_hz=250e3).point, point)
        self.assertFalse(loop.solve(input_voltage=1.1).points)
        self.assertTrue(loop.solve(input_voltage=1.).unresolved)  # non-isolated equilibria
        np.testing.assert_allclose(loop.transient(40e-6, threshold=.5).duty, .5, atol=1e-10)

    def test_forced_state_sampling_and_resume(self):
        loop = Loop.from_state_space([[0]], [1.], [1.], -10., input_B=[-1.], input_D=.2)
        schedule = [(0., .25), (.5, -.25)]
        run = loop.transient(1., input_voltage=schedule)
        wave = run.sample(4.)
        np.testing.assert_array_equal(wave.input_voltage, [.25, .25, -.25, -.25])
        np.testing.assert_allclose(wave.threshold, -.2 * wave.input_voltage)
        np.testing.assert_allclose(wave.feedback, np.array([0., .1875, .375, .6875]) - 10.)
        head = loop.transient(.5, input_voltage=schedule)
        tail = loop.transient(.5, initial=head.final_state)
        np.testing.assert_allclose(tail.final_state.x, [1.])
        np.testing.assert_allclose(tail.final_state.x, run.final_state.x)

    def test_constrained_orbit_with_second_state(self):
        loop = Loop.from_state_space([[0, 0], [0, -1e5]], [1e6, 1e5], [1., .15], -1.,
                                     input_B=[-1e6, -1e5], input_D=.1)
        point, = loop.solve(input_voltage=.2).points
        self.assertAlmostEqual(point.duty, .6)
        # The free response includes a neutral time-shift multiplier. The
        # other one includes event-time correction, not just exp(-1e5*T).
        period = 1 / point.frequency_hz
        mid = loop.transient(.25 * period, initial=point)
        measured = free_multipliers(loop, mid.final_state, period, mid.poles)
        np.testing.assert_allclose(np.sort(abs(measured)), [point.spectral_radius, 1.], atol=1e-6)
        run = loop.transient(.0005, input_voltage=.2)
        np.testing.assert_allclose(run.frequency_hz[-5:], point.frequency_hz, rtol=1e-8)
        np.testing.assert_allclose(loop.transient(40e-6, initial=point).duty, .6, atol=1e-9)

    def test_threshold_tolerance_is_invariant_to_state_units(self):
        for scale in (1e-12, 1., 1e12):
            loop = Loop.from_state_space([[-1e5]], [1e5 * scale], [1 / scale], delay=1e-6)
            point, = loop.solve(input_voltage=.2).points
            self.assertAlmostEqual(point.duty, .5910533317, delta=1e-8)

    def test_batch_input_path_and_rail(self):
        loop = Loop.from_state_space([[-1e5]], [1e5], [1], delay=1e-6,
                                     input_B=[[-2e5], [-1e5]], input_D=[0., -1.])
        results = loop.solve(input_voltage=.1)
        for r, run in zip(results, loop.transient(.0002, input_voltage=.1), strict=True):
            point, = r.points
            self.assertAlmostEqual(point.duty, .591053, delta=1e-6)
            self.assertIs(r.classify(run, target_frequency_hz=250e3).point, point)
        for r, run in zip(loop.solve(input_voltage=2), loop.transient(.001, input_voltage=2), strict=True):
            self.assertEqual(r.rails[0].output, 1)
            self.assertIs(r.classify(run, target_frequency_hz=250e3).outcome, Outcome.RAIL)

    def test_classifier_rejects_stale_or_incomplete_cycles(self):
        short = self.loop.transient(1e-6)
        limited = self.loop.transient(.001, max_events=2)
        changed = self.loop.transient(.001, input_voltage=[(0, .1), (.00099999, 0)])
        for trace, expected in ((short, Outcome.UNSETTLED), (limited, Outcome.UNRESOLVED),
                                (changed, Outcome.UNSETTLED)):
            self.assertIs(self.idle.classify(trace, target_frequency_hz=500e3).outcome, expected)
        other = Loop(*reconstructed(NCORE))
        with self.assertRaises(ValueError):
            self.idle.classify(other.transient(.001), target_frequency_hz=500e3)
        with self.assertRaises(ValueError):
            self.idle.classify(self.loop.transient(.001, input_voltage=.1), target_frequency_hz=500e3)
        with self.assertRaises(ValueError):
            other.transient(.001, initial=self.idle.points[0])

    def test_validation(self):
        for kw in ({'duties': .5}, {'include_invalid': True}, {'stability': False}):
            with self.assertRaises(ValueError):
                self.loop.solve(input_voltage=0, **kw)
        for v in (np.inf, [0., 1.]):
            with self.assertRaises(ValueError):
                self.loop.solve(input_voltage=v)
        with self.assertRaises(ValueError):
            self.loop.transient(.001, input_voltage=.1, threshold=.1)
        with self.assertRaises(ValueError):
            Loop.from_state_space([[0]], [1], [1], input_B=[1, 2])
