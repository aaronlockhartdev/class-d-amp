import unittest
from dataclasses import replace

import numpy as np
from test_transient import free_multipliers

from experiments.reference_loops import NCORE, direct_input
from socd.sim import Amplifier, Outcome, SolverOptions, TransientStatus


class OperatingTests(unittest.TestCase):
    def test_constant_bias_allows_a_continuum_of_duties(self):
        amp = Amplifier(np.diag([-1e5, 0.]), [[1e5, 0], [0, 0]], [[1, 1], [0, 1]],
                        [[0, -1], [0, 0]], 1e-6)
        result = amp.solve(.3)
        self.assertTrue(result.dc_compatible and result.free_duty and result.unresolved)
        for duty in (.35, .5, .65):
            point = min(result.points, key=lambda p, duty=duty: abs(p.duty - duty))
            self.assertAlmostEqual(point.duty, duty, delta=.025)
            self.assertAlmostEqual(point.spectral_radius, 1.)
            trace = amp.transient(100e-6, initial=point)
            self.assertGreater(len(trace.duty), 10)
            np.testing.assert_allclose(trace.duty, point.duty, atol=1e-9)

    def test_translated_family_is_the_same_switching_mode(self):
        b = np.tile([1e6, -1e6], (3, 1))
        amp = Amplifier(np.zeros((3, 3)), b, [[.25, .25, .5], [1, 0, 0]], [[-1, 0], [0, 0]])
        diag = amp.minimality()
        self.assertEqual((diag.uncontrollable, diag.unobservable, diag.free_offsets), (2, 1, 2))
        self.assertEqual(amp.loop.minimality().unobservable, 2)
        result = amp.solve(.2)
        point, = result.points
        directions = point.free_directions
        np.testing.assert_allclose(directions.T @ directions, np.eye(2), atol=1e-12)
        np.testing.assert_allclose(point.multipliers, [1., 1.], atol=1e-10)
        shifted = replace(point.state, x=point.state.x + directions @ [1., -2.])
        run = amp.transient(100e-6, initial=shifted)
        self.assertGreater(run.duty.size, 20)
        np.testing.assert_allclose(run.duty, .6, atol=1e-10)
        self.assertIs(result.classify(run, target_frequency_hz=250e3).point, point)
        with self.assertRaises(ValueError):
            amp.recovery(point, [[0.]], duration=.001)

    @classmethod
    def setUpClass(cls):
        cls.amp = direct_input(NCORE)
        cls.idle = cls.amp.solve(input_voltage=0.)

    def test_ncore_idle_and_overload(self):
        r = self.idle
        self.assertFalse(r.unresolved)
        self.assertEqual([p.stable for p in r.points], [True, False, True])
        np.testing.assert_allclose([p.frequency_hz for p in r.points], [25585, 68210, 496146], atol=1.)
        np.testing.assert_allclose([p.duty for p in r.points], .5)
        startup = self.amp.transient(.002)
        release = self.amp.transient(.002, input_voltage=[(0, 0), (.0005, 2), (.001, 0)])
        for run, i, expected in ((startup, 2, Outcome.TARGET), (release, 0, Outcome.COMPETING)):
            match = r.classify(run, target_frequency_hz=500e3)
            self.assertIs(match.outcome, expected)
            self.assertIs(match.point, r.points[i])

    def test_one_input_different_duties(self):
        r = self.amp.solve(input_voltage=.1)
        self.assertFalse(r.unresolved)
        np.testing.assert_allclose([p.duty for p in r.points], [.523319, .549641, .549895], atol=1e-6)
        for result in (self.idle, r):
            for p in result.points:
                if not p.stable:
                    continue
                run = self.amp.transient(9 / p.frequency_hz, initial=p)
                self.assertEqual(run.status, TransientStatus.OK)
                np.testing.assert_allclose(run.duty, p.duty, atol=1e-9)
                self.assertIs(result.classify(run, target_frequency_hz=500e3).point, p)

    def test_opposite_perturbations_of_unstable_orbit(self):
        middle = self.idle.points[1]
        state = self.amp.transient(.25 / middle.frequency_hz, initial=middle).final_state
        for dx, expected in [(-1e-7, Outcome.COMPETING), (1e-7, Outcome.TARGET)]:
            run = self.amp.transient(.002, initial=replace(state, x=state.x + dx))
            self.assertAlmostEqual(run.frequency_hz[0] / middle.frequency_hz, 1., delta=.001)
            self.assertIs(self.idle.classify(run, target_frequency_hz=5e5).outcome, expected)

    def test_integrator_mean_and_period(self):
        # x' = 1e6 (u - r). A change at the comparator alone cannot change its mean.
        amp = Amplifier([[0]], [[1e6, -1e6]], [[1], [0]], [[-1, 0], [1, 0]])
        for v in (-.5, 0., .5):
            result = amp.solve(input_voltage=v)
            point, = result.points
            self.assertTrue(point.stable)
            self.assertAlmostEqual(point.duty, (1 + v) / 2)
            self.assertAlmostEqual(point.frequency_hz, 250e3 * (1 - v*v), delta=1e-5)
            trace = amp.transient(100e-6, input_voltage=v)
            np.testing.assert_allclose(trace.duty, point.duty, atol=1e-10)
            self.assertIs(result.classify(trace, target_frequency_hz=250e3).point, point)
        self.assertFalse(amp.solve(input_voltage=1.1).points)
        self.assertTrue(amp.solve(input_voltage=1.).unresolved)  # non-isolated equilibria
        np.testing.assert_allclose(amp.loop.transient(40e-6, threshold=.5).duty, .5, atol=1e-10)

    def test_forced_state_sampling_and_resume(self):
        amp = Amplifier([[0]], [[1., -1.]], [[1.], [2.]], [[-10., .2], [3., 4.]])
        schedule = [(0., .25), (.5, -.25)]
        run = amp.transient(1., input_voltage=schedule)
        wave = run.sample(4.)
        np.testing.assert_array_equal(wave.input_voltage, [.25, .25, -.25, -.25])
        np.testing.assert_allclose(wave.threshold, -.2 * wave.input_voltage)
        np.testing.assert_allclose(wave.feedback, np.array([0., .1875, .375, .6875]) - 10.)
        np.testing.assert_allclose(wave.output, [4., 4.375, 2.75, 3.375])
        head = amp.transient(.5, input_voltage=schedule)
        tail = amp.transient(.5, initial=head.final_state)
        np.testing.assert_allclose(tail.final_state.x, [1.])
        np.testing.assert_allclose(tail.final_state.x, run.final_state.x)

    def test_constrained_orbit_with_second_state(self):
        amp = Amplifier([[0, 0], [0, -1e5]], [[1e6, -1e6], [1e5, -1e5]],
                         [[1., .15], [0., 1.]], [[-1., .1], [0., 0.]])
        point, = amp.solve(input_voltage=.2).points
        self.assertAlmostEqual(point.duty, .6)
        # The free response includes a neutral time-shift multiplier. The
        # other one includes event-time correction, not just exp(-1e5*T).
        period = 1 / point.frequency_hz
        mid = amp.transient(.25 * period, initial=point)
        measured = free_multipliers(amp, mid.final_state, period, mid.poles)
        np.testing.assert_allclose(np.sort(abs(measured)), [point.spectral_radius, 1.], atol=1e-6)
        run = amp.transient(.0005, input_voltage=.2)
        np.testing.assert_allclose(run.frequency_hz[-5:], point.frequency_hz, rtol=1e-8)
        np.testing.assert_allclose(amp.transient(40e-6, initial=point).duty, .6, atol=1e-9)

    def test_threshold_tolerance_is_invariant_to_state_units(self):
        for scale in (1e-12, 1., 1e12):
            amp = Amplifier([[-1e5]], [[1e5 * scale, 0]], [[1 / scale], [0]], [[0, -1], [1, 0]], 1e-6)
            point, = amp.solve(input_voltage=.2).points
            self.assertAlmostEqual(point.duty, .5910533317, delta=1e-8)

    def test_batch_input_path_and_rail(self):
        amp = Amplifier([[-1e5]], [[[1e5, -2e5]], [[1e5, -1e5]]], [[1], [0]],
                         [[[0, 0], [1, 0]], [[0, -1], [1, 0]]], 1e-6)
        results = amp.solve(input_voltage=.1)
        for r, run in zip(results, amp.transient(.0002, input_voltage=.1), strict=True):
            point, = r.points
            self.assertAlmostEqual(point.duty, .591053, delta=1e-6)
            self.assertIs(r.classify(run, target_frequency_hz=250e3).point, point)
        for r, run in zip(amp.solve(input_voltage=2), amp.transient(.001, input_voltage=2), strict=True):
            self.assertEqual(r.rails[0].bridge, 1)
            self.assertIs(r.classify(run, target_frequency_hz=250e3).outcome, Outcome.RAIL)

    def test_classifier_rejects_stale_or_incomplete_cycles(self):
        short = self.amp.transient(1e-6)
        limited = self.amp.transient(.001, max_events=2)
        changed = self.amp.transient(.001, input_voltage=[(0, .1), (.00099999, 0)])
        for trace, expected in ((short, Outcome.UNSETTLED), (limited, Outcome.UNRESOLVED),
                                (changed, Outcome.UNSETTLED)):
            self.assertIs(self.idle.classify(trace, target_frequency_hz=500e3).outcome, expected)
        other = direct_input(NCORE)
        with self.assertRaises(ValueError):
            self.idle.classify(other.transient(.001), target_frequency_hz=500e3)
        with self.assertRaises(ValueError):
            self.idle.classify(self.amp.transient(.001, input_voltage=.1), target_frequency_hz=500e3)
        with self.assertRaises(ValueError):
            other.transient(.001, initial=self.idle.points[0])

    def test_validation(self):
        with self.assertRaises(ValueError):
            self.amp.solve(0, options=SolverOptions(stability=False))
        with self.assertRaises(TypeError):
            self.amp.solve(0, duties=.5)
        for v in (np.inf, [0., 1.]):
            with self.assertRaises(ValueError):
                self.amp.solve(input_voltage=v)
        with self.assertRaises(TypeError):
            self.amp.transient(.001, input_voltage=.1, threshold=.1)
        with self.assertRaises(ValueError):
            Amplifier([[0]], [1], [1], 0)
