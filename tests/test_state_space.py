import unittest
from dataclasses import replace

import numpy as np
from reference_loops import (
    AES_FIRST,
    AES_SECOND,
    NCORE,
    cascade,
    figure2,
    fixture_loop,
    philips_ucd,
    reconstructed,
)
from scipy.integrate import solve_ivp
from scipy.signal import tf2ss
from test_stability import perturbed_radius

from socd.sim import Analytic, Loop, Status, Switching, harmonic_error

run = Switching().run


class StateSpaceTests(unittest.TestCase):
    def test_high_orders_against_state_cascade(self):
        f = np.r_[0.0, np.geomspace(20, 1e9, 300)]
        for order in range(3, 13):
            physical, factored = cascade(order)
            np.testing.assert_allclose(physical.response(f), factored.response(f), rtol=1e-10)
            for model in (physical, factored):
                self.assertAlmostEqual(model.response(0.0).real, 1.0)
                (point,) = Analytic().solve(model)
                self.assertTrue(point.stable)
                trace = run(model, 3 / point.frequency_hz, initial=point)
                self.assertIs(trace.status, Status.OK)
                self.assertEqual(trace.frequency_hz.size, 2)
                np.testing.assert_allclose(trace.frequency_hz, point.frequency_hz, rtol=1e-8)

    def test_cancelling_pair_with_one_real_zero(self):
        pair = [-2.5e5 + 8.5e5j, -2.5e5 - 8.5e5j]
        poles = [-1.84e5 + 1.23e5j, -1.84e5 - 1.23e5j, -2.4e6, *pair]
        loop = Loop.from_zpk([-7e5, *pair], poles, 1.68e11, delay=150e-9)
        (point,) = Analytic().solve(loop)
        hz = point.frequency_hz
        self.assertAlmostEqual(hz, 519286.0, delta=1.0)
        np.testing.assert_allclose(point.spectral_radius, np.exp(-2.5e5 / hz), rtol=1e-9)
        trace = run(loop, 3 / hz, initial=point)
        self.assertEqual(trace.status, Status.OK)
        np.testing.assert_allclose(trace.frequency_hz, hz, rtol=1e-8)

    def test_multiple_feedback_sources_share_one_lc(self):
        l, c = 30e-6, 680e-9
        for r, expected in [(2.0, 470661), (4.0, 339011), (8.0, 243206)]:
            loop = Loop.from_state_space(
                [[0, -1 / l], [1 / c, -1 / (r * c)]], [1 / l, 0], [0.1, 0.8], 5e-5, delay=150e-9
            )
            (point,) = Analytic().solve(loop)
            self.assertTrue(point.stable)
            self.assertAlmostEqual(point.frequency_hz, expected, delta=0.5)
            trace = run(loop, 0.0004)
            self.assertAlmostEqual(trace.frequency_hz[-1], point.frequency_hz, delta=1e-4)
            self.assertAlmostEqual(harmonic_error(loop, point.frequency_hz, harmonics=5000), 0.0, delta=1e-7)

    def test_repeated_state_resonances_do_not_split(self):
        w = 2 * np.pi * 500e3
        a = np.kron(np.eye(6), [[-200, -w], [w, -200]])
        b = np.tile([1.0, 0.0], 6)
        model = Loop.from_state_space(a, b, b / 6)
        expected = 0.5 / 200 + 0.5 / (200 + 2j * w)
        np.testing.assert_allclose(model.response(500e3), expected, rtol=1e-9)
        self.assertEqual(len(model.poles), 12)

    def test_clustered_resonances_keep_supplied_roots(self):
        w = 2 * np.pi * 500e3
        pair = np.array([1j * w, -1j * w])
        # Expanding these five pairs into coefficients destroys the near-resonance response.
        loop = Loop.from_zpk(np.tile(pair - 100, 5), np.tile(pair - 200, 5), 1.0)
        expected = (0.5 * (100 + 2j * w) / (200 + 2j * w)) ** 5
        np.testing.assert_allclose(loop.response(500e3), expected, rtol=1e-12)

    def test_reference_models_match_modal_fast_path(self):
        circuits = [
            (*[p.coef for p in figure2(4)], 150e-9),
            philips_ucd(),
            *map(reconstructed, (AES_FIRST, AES_SECOND, NCORE)),
        ]
        for num, den, delay in circuits:
            reference = fixture_loop(num, den, delay)
            loop = Loop.from_state_space(*tf2ss(num[::-1], den[::-1]), delay=delay)
            for h in [0.3, 0.5]:
                actual = Analytic().solve(loop, h)
                expected = Analytic().solve(reference, h)
                for a, b in zip(actual, expected, strict=True):
                    for name in ("frequency_hz", "dc_gain", "dc_input", "spectral_radius"):
                        np.testing.assert_allclose(getattr(a, name), getattr(b, name), rtol=1e-7, atol=1e-12)
                    period = 1 / a.frequency_hz
                    trace = run(loop, 2.5 * period, initial=a)
                    self.assertIs(trace.status, Status.OK)
                    self.assertEqual(trace.periods_s.size, 2)
                    np.testing.assert_allclose(trace.periods_s, period, rtol=1e-7)
            trace = run(loop, 100e-6)
            self.assertIs(trace.status, Status.OK)
            np.testing.assert_allclose(
                trace.switching_times_s, run(reference, 100e-6).switching_times_s, atol=1e-13, rtol=1e-8
            )

    def test_nondiagonal_integrators_keep_physical_coordinates(self):
        a = np.array([[0.0, 3.0], [0.0, 0.0]])
        b, c = np.array([0.0, 2.0]), np.array([3.0, 4.0])
        loop = Loop.from_state_space(a, b, c, 0.25)
        a[0, 1] = 0  # Constructor owns a snapshot.
        trace = run(loop, 0.5, drive=100)
        np.testing.assert_allclose(trace.final_state.x, [0.75, 1.0])
        wave = trace.sample(100.0)
        np.testing.assert_allclose(wave.feedback, 9 * wave.time_s**2 + 8 * wave.time_s + 0.25)
        state = replace(trace.final_state, x=np.array([1.0, 2.0]))
        np.testing.assert_allclose(run(loop, 0.5, initial=state).final_state.x, [4.75, 3.0])

    def test_growing_complex_modes_and_hidden_crossing(self):
        a = np.array([[0.0, 1.0], [-25.0, 1.0]])
        b = np.array([0.0, 25.0])
        loop = Loop.from_state_space(a, b, [1.0, 0.0], delay=3.0)
        trace = run(loop, 1.25, drive=1.4)
        ref = solve_ivp(
            lambda t, x: a @ x + b,
            (0.0, 1.25),
            [0.0, 0.0],
            method="DOP853",
            events=lambda t, x: x[0] - 1.4,
            rtol=1e-12,
            atol=1e-14,
        )
        self.assertIs(trace.status, Status.OK)
        self.assertEqual(trace.comparator_times_s.size, 2)
        np.testing.assert_allclose(trace.comparator_times_s, ref.t_events[0], atol=1e-11, rtol=0)
        np.testing.assert_allclose(trace.final_state.x, ref.y[:, -1], atol=1e-11)

    def test_repeated_and_nearby_poles(self):
        for poles in ([-1e6, -1e6], [-1e6, -1e6 - 1], [-1e6] * 4):
            loop = Loop.from_zpk([], poles, 1e6 ** len(poles), delay=300e-9)
            for h in (0.3, 0.5):
                (point,) = Analytic().solve(loop, h)
                freq = point.frequency_hz
                radius = perturbed_radius(([1e6 ** len(poles)], np.poly(poles)[::-1], loop.delay), h, freq)
                self.assertAlmostEqual(point.spectral_radius, radius, delta=1e-5)
                trace = run(loop, 4 / freq, initial=point)
                self.assertIs(trace.status, Status.OK)
                np.testing.assert_allclose(trace.duty, h, atol=1e-9)

    def test_delayed_jump_and_instantaneous_chatter(self):
        loop = Loop.from_state_space([[-1.0]], [1.0], [0.1], 1.0, delay=0.125)
        trace = run(loop, 0.5)
        np.testing.assert_array_equal(trace.comparator_times_s, [0.0, 0.125, 0.25, 0.375, 0.5])
        np.testing.assert_array_equal(trace.switching_times_s, [0.125, 0.25, 0.375, 0.5])
        np.testing.assert_array_equal(np.sign(trace.sample(8.0).feedback), [1, -1, 1, -1])
        self.assertIs(run(fixture_loop([1], [1]), 1.0).status, Status.UNRESOLVED)
        self.assertIs(run(fixture_loop([1], [1], 0.1), 1.0).status, Status.OK)

    def test_ports_dc_balance_and_sampling(self):
        # Drive enters both the derivative and comparator. The meter sees all three signals.
        loop = Loop.from_ports([[-1e5]], [[1e5, -1e5]], [[1], [2]], [[0, -0.5], [3, 4]], delay=1e-6)
        (point,) = Analytic().solve(loop, 0.3)
        self.assertAlmostEqual(1.5 * point.state.drive, point.dc_input - 0.4)
        trace = run(loop, 100e-6, initial=point)
        self.assertIs(trace.status, Status.OK)
        np.testing.assert_allclose(trace.duty, 0.3)
        wave = trace.sample(5e6)
        np.testing.assert_allclose(wave.threshold, 0.5 * point.state.drive)
        np.testing.assert_allclose(wave.output, 2 * wave.feedback + 3 * wave.bridge + 4 * wave.drive)
        self.assertAlmostEqual(trace.frequency_hz[-1], point.frequency_hz, delta=1e-6)
