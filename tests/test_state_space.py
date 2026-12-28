import unittest
from dataclasses import replace

import numpy as np
from reference_loops import AES_FIRST, AES_SECOND, NCORE, philips_ucd, reconstructed
from scipy.integrate import solve_ivp
from scipy.signal import tf2ss
from test_putzeys import figure2
from test_stability import perturbed_radius

from socd import Loop, SolveStatus, TransientStatus


class StateSpaceTests(unittest.TestCase):
    def test_reference_models_match_modal_fast_path(self):
        circuits = [(*[p.coef for p in figure2(4)], 150e-9), philips_ucd(),
                    *map(reconstructed, (AES_FIRST, AES_SECOND, NCORE))]
        for num, den, delay in circuits:
            reference = Loop(num, den, delay)
            loop = Loop.from_state_space(*tf2ss(num[::-1], den[::-1]), delay)
            expected = reference.solve([.3, .5]).branches
            for a, b in zip(loop.solve([.3, .5]).branches, expected, strict=True):
                np.testing.assert_array_equal(a.stability_status, b.stability_status)
                for field in ('frequency_hz', 'dc_gain', 'refined_frequency_hz', 'spectral_radius'):
                    np.testing.assert_allclose(getattr(a, field), getattr(b, field), rtol=1e-7)
                period = 1 / a.refined_frequency_hz[0]
                trace = loop.transient(2.5 * period, initial=(a, 0))
                self.assertIs(trace.status, TransientStatus.OK)
                self.assertEqual(trace.periods_s.size, 2)
                np.testing.assert_allclose(trace.periods_s, period, rtol=1e-7)
            run = loop.transient(100e-6)
            self.assertIs(run.status, TransientStatus.OK)
            np.testing.assert_allclose(run.switching_times_s, reference.transient(100e-6).switching_times_s,
                                       atol=1e-13, rtol=1e-8)

    def test_nondiagonal_integrators_keep_physical_coordinates(self):
        a = np.array([[0., 3.], [0., 0.]])
        b, c = np.array([0., 2.]), np.array([3., 4.])
        loop = Loop.from_state_space(a, b, c, .25)
        a[0, 1] = 0  # Constructor owns a snapshot.
        run = loop.transient(.5, threshold=100)
        np.testing.assert_allclose(run.final_state.x, [.75, 1.])
        wave = run.sample(100.)
        np.testing.assert_allclose(wave.feedback, 9 * wave.time_s**2 + 8 * wave.time_s + .25)
        state = replace(run.final_state, x=np.array([1., 2.]))
        np.testing.assert_allclose(loop.transient(.5, initial=state).final_state.x, [4.75, 3.])

    def test_growing_complex_modes_and_hidden_crossing(self):
        a = np.array([[0., 1.], [-25., 1.]])
        b = np.array([0., 25.])
        loop = Loop.from_state_space(a, b, [1., 0.], delay=3.)
        run = loop.transient(1.25, threshold=1.4)
        ref = solve_ivp(lambda t, x: a @ x + b, (0., 1.25), [0., 0.], method='DOP853',
                        events=lambda t, x: x[0] - 1.4, rtol=1e-12, atol=1e-14)
        self.assertIs(run.status, TransientStatus.OK)
        self.assertEqual(run.comparator_times_s.size, 2)
        np.testing.assert_allclose(run.comparator_times_s, ref.t_events[0], atol=1e-11, rtol=0)
        np.testing.assert_allclose(run.final_state.x, ref.y[:, -1], atol=1e-11)

    def test_repeated_and_nearby_poles(self):
        for poles in ([-1e6, -1e6], [-1e6, -1e6-1], [-1e6]*4):
            loop = Loop.from_zpk([], poles, 1e6**len(poles), 300e-9)
            branch, = loop.solve([.3, .5]).branches
            self.assertTrue(branch.stable.all())
            for j, h in enumerate(branch.duties):
                freq = branch.refined_frequency_hz[j]
                radius = perturbed_radius((loop.numerator, loop.denominator, loop.delay), h, freq)
                self.assertAlmostEqual(branch.spectral_radius[j], radius, delta=1e-5)
                trace = loop.transient(4 / freq, initial=(branch, j))
                self.assertIs(trace.status, TransientStatus.OK)
                np.testing.assert_allclose(trace.duty, h, atol=1e-9)

    def test_integrator_dc_balance_and_zero_delay_hysteresis(self):
        for loop in (Loop.from_state_space([[0]], [1e6], [1], -1), Loop([1e6, -1], [0, 1])):
            result = loop.solve([.25, .5, .75])
            br, = result.branches
            drift = SolveStatus.NO_DC_EQUILIBRIUM
            np.testing.assert_array_equal(result.status, [drift, SolveStatus.OK, drift])
            np.testing.assert_array_equal(br.status, result.status)
            self.assertFalse(loop.characterize(mode='screen', stability=False).full_duty_coverage)
            with self.assertRaises(ValueError):
                loop.transient(20e-6, initial=(br, 0))
            run = loop.transient(20e-6, initial=(br, 1))
            self.assertIs(run.status, TransientStatus.OK)
            np.testing.assert_allclose(run.frequency_hz, 250e3)
            np.testing.assert_allclose(run.sample(1e6).feedback[:4], [-2, -1, 2, 1], atol=1e-12)

    def test_delayed_jump_and_instantaneous_chatter(self):
        loop = Loop.from_state_space([[-1.]], [1.], [.1], 1., .125)
        run = loop.transient(.5)
        np.testing.assert_array_equal(run.comparator_times_s, [0., .125, .25, .375, .5])
        np.testing.assert_array_equal(run.switching_times_s, [.125, .25, .375, .5])
        np.testing.assert_array_equal(np.sign(run.sample(8.).feedback), [1, -1, 1, -1])
        self.assertIs(Loop([1], [1]).transient(1.).status, TransientStatus.UNRESOLVED)
        self.assertIs(Loop([1], [1], .1).transient(1.).status, TransientStatus.OK)

    def test_broadcast_and_validation(self):
        loop = Loop.from_state_space([[[-1e5]], [[1e5]]], [1e5], [1], delay=[1e-6, 1e-6])
        traces = loop.transient(20e-6)
        for i, br in enumerate(loop.solve().branches):
            self.assertEqual(i, br.loop_index)
            np.testing.assert_allclose(traces[i].frequency_hz, br.refined_frequency_hz.item())
        for args in (([1], [1], [1]), ([[1, 2]], [1], [1]), ([[0]], [1, 2], [1]),
                     ([[0]], [1], [1j]), ([[0]], [1], [1], np.nan)):
            with self.assertRaises(ValueError):
                Loop.from_state_space(*args)
