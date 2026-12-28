import unittest
from dataclasses import replace

import numpy as np
from reference_loops import (
    AES_FIRST,
    AES_SECOND,
    NCORE,
    cascade,
    fixture_loop,
    philips_ucd,
    reconstructed,
)
from scipy.integrate import solve_ivp
from scipy.signal import tf2ss
from test_putzeys import figure2
from test_stability import perturbed_radius

from socd.sim import Amplifier, Loop, SolverOptions, SolveStatus, TransientStatus


class StateSpaceTests(unittest.TestCase):
    def test_minimality_preserves_hidden_modes(self):
        amp = Amplifier(np.diag([-1e5, -2e5]), np.eye(2), np.eye(2), np.zeros((2, 2)))
        self.assertTrue(amp.minimality().minimal)
        feedback = amp.loop.minimality()
        self.assertEqual((feedback.order, feedback.uncontrollable, feedback.unobservable), (2, 1, 1))
        models = Loop.from_zpk([[-1.], [-2.]], [-1., -3.], 1.)
        hidden, minimal = models.minimality()
        self.assertFalse(hidden.minimal)
        self.assertTrue(minimal.minimal)

    def test_constant_hidden_state_is_a_neutral_direction(self):
        amp = Amplifier(np.diag([-1e5, 0.]), [[1e5, 0], [0, 0]], [[1, 0], [0, 1]],
                        [[0, -1], [0, 0]], 1e-6)
        point, = amp.solve(.3).points
        self.assertAlmostEqual(point.duty, .636618526)
        self.assertAlmostEqual(point.spectral_radius, 1.)
        self.assertEqual(point.free_directions.shape, (2, 1))

    def test_high_orders_against_state_cascade(self):
        f = np.r_[0., np.geomspace(20, 1e9, 300)]
        for order in range(3, 13):
            physical, factored = cascade(order)
            # Evaluate the state equations directly, independently of the root extraction.
            m = physical._systems[0]
            s = 2j*np.pi*f
            voltage = np.linalg.solve(s[:, None, None]*np.eye(order) - m.a, m.b[:, None])
            expected = (np.sum(voltage[..., 0]*m.c, axis=1) + m.d)*np.exp(-s*physical.delay)
            for model in (physical, factored):
                np.testing.assert_allclose(model.response(f), expected, rtol=1e-10)
                self.assertAlmostEqual(model.response(0.).real, 1.)
                br, = model.solve().branches
                self.assertTrue(br.stable.item())
                hz = br.refined_frequency_hz.item()
                trace = model.transient(3/hz, initial=br)
                self.assertIs(trace.status, TransientStatus.OK)
                self.assertEqual(trace.frequency_hz.size, 2)
                np.testing.assert_allclose(trace.frequency_hz, hz, rtol=1e-8)

    def test_cancelling_pair_with_one_real_zero(self):
        # The cancelled pair still contributes two eigenvalues to the return map.
        pair = [-2.5e5+8.5e5j, -2.5e5-8.5e5j]
        poles = [-1.84e5+1.23e5j, -1.84e5-1.23e5j, -2.4e6, *pair]
        loop = Loop.from_zpk([-7e5, *pair], poles, 1.68e11, 150e-9)
        branch, = loop.solve().branches
        hz = branch.refined_frequency_hz.item()
        self.assertAlmostEqual(hz, 519286., delta=1.)
        np.testing.assert_allclose(branch.spectral_radius, np.exp(-2.5e5/hz), rtol=1e-9)
        trace = loop.transient(3/hz, initial=branch)
        self.assertEqual(trace.status, TransientStatus.OK)
        np.testing.assert_allclose(trace.frequency_hz, hz, rtol=1e-8)

    def test_single_system_row_broadcasts_across_delays(self):
        amp = Amplifier([[[-1e5]]], [[1e5, 0]], [[1], [1]], [[0, -1], [0, 0]], [1e-6, 1.1e-6])
        self.assertEqual(amp.response([1e3]).shape, (2, 1))
        self.assertEqual(len(amp.loop.transient(10e-6)), 2)
    def test_multiple_feedback_sources_share_one_lc(self):
        # x = [inductor current, capacitor voltage]; all three signals feed back.
        l, c = 30e-6, 680e-9
        loads = np.array([2., 4., 8.])
        a = [[[0, -1/l], [1/c, -1/(r*c)]] for r in loads]
        loop = Loop(a, [1/l, 0], [.1, .8], 5e-5, delay=150e-9)
        f = np.geomspace(20, 1e7)
        s = 2j*np.pi*f
        admittance = s*c + 1/loads[:, None]
        expected = 5e-5 + (.8 + .1*admittance)/(1 + s*l*admittance)
        np.testing.assert_allclose(loop.response(f), expected*np.exp(-150e-9*s), rtol=1e-11)
        runs = loop.solve().branches
        self.assertEqual([b.loop_index for b in runs if b.stable.item()], [0, 1, 2])
        np.testing.assert_allclose([b.frequency_hz.item() for b in runs], [470662, 339012, 243207], atol=1)

    def test_repeated_state_resonances_do_not_split(self):
        w = 2*np.pi*500e3
        a = np.kron(np.eye(6), [[-200, -w], [w, -200]])
        b = np.tile([1., 0.], 6)
        model = Loop(a, b, b/6)
        expected = .5/200 + .5/(200+2j*w)
        np.testing.assert_allclose(model.response(500e3), expected, rtol=1e-9)
        self.assertEqual(len(model.poles), 12)
    def test_clustered_resonances_keep_supplied_roots(self):
        w = 2*np.pi*500e3
        pair = np.array([1j*w, -1j*w])
        # Expanding these five pairs into coefficients destroys the near-resonance response.
        loop = Loop.from_zpk(np.tile(pair-100, 5), np.tile(pair-200, 5), 1.)
        expected = (.5*(100+2j*w)/(200+2j*w))**5
        np.testing.assert_allclose(loop.response(500e3), expected, rtol=1e-12)
    def test_reference_models_match_modal_fast_path(self):
        circuits = [(*[p.coef for p in figure2(4)], 150e-9), philips_ucd(),
                    *map(reconstructed, (AES_FIRST, AES_SECOND, NCORE))]
        for num, den, delay in circuits:
            reference = fixture_loop(num, den, delay)
            loop = Loop(*tf2ss(num[::-1], den[::-1]), delay)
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
        loop = Loop(a, b, c, .25)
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
        loop = Loop(a, b, [1., 0.], delay=3.)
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
                radius = perturbed_radius(([1e6**len(poles)], np.poly(poles)[::-1], loop.delay), h, freq)
                self.assertAlmostEqual(branch.spectral_radius[j], radius, delta=1e-5)
                trace = loop.transient(4 / freq, initial=(branch, j))
                self.assertIs(trace.status, TransientStatus.OK)
                np.testing.assert_allclose(trace.duty, h, atol=1e-9)

    def test_integrator_dc_balance_and_zero_delay_hysteresis(self):
        for loop in (Loop([[0]], [1e6], [1], -1), fixture_loop([1e6, -1], [0, 1])):
            result = loop.solve([.25, .5, .75])
            br, = result.branches
            drift = SolveStatus.NO_DC_EQUILIBRIUM
            np.testing.assert_array_equal(result.status, [drift, SolveStatus.OK, drift])
            np.testing.assert_array_equal(br.status, result.status)
            self.assertFalse(loop.characterize(mode='screen', options=SolverOptions(stability=False)).full_duty_coverage)
            with self.assertRaises(ValueError):
                loop.transient(20e-6, initial=(br, 0))
            run = loop.transient(20e-6, initial=(br, 1))
            self.assertIs(run.status, TransientStatus.OK)
            np.testing.assert_allclose(run.frequency_hz, 250e3)
            np.testing.assert_allclose(run.sample(1e6).feedback[:4], [-2, -1, 2, 1], atol=1e-12)

    def test_delayed_jump_and_instantaneous_chatter(self):
        loop = Loop([[-1.]], [1.], [.1], 1., .125)
        run = loop.transient(.5)
        np.testing.assert_array_equal(run.comparator_times_s, [0., .125, .25, .375, .5])
        np.testing.assert_array_equal(run.switching_times_s, [.125, .25, .375, .5])
        np.testing.assert_array_equal(np.sign(run.sample(8.).feedback), [1, -1, 1, -1])
        self.assertIs(fixture_loop([1], [1]).transient(1.).status, TransientStatus.UNRESOLVED)
        self.assertIs(fixture_loop([1], [1], .1).transient(1.).status, TransientStatus.OK)

    def test_broadcast_and_validation(self):
        loop = Loop([[[-1e5]], [[1e5]]], [1e5], [1], delay=[1e-6, 1e-6])
        traces = loop.transient(20e-6)
        for i, br in enumerate(loop.solve().branches):
            self.assertEqual(i, br.loop_index)
            np.testing.assert_allclose(traces[i].frequency_hz, br.refined_frequency_hz.item())
        for args in (([1], [1], [1]), ([[1, 2]], [1], [1]), ([[0]], [1, 2], [1]),
                     ([[0]], [1], [1j]), ([[0]], [1], [1], np.nan)):
            with self.assertRaises(ValueError):
                Loop(*args)
