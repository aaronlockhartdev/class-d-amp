import unittest

import numpy as np
from reference_loops import figure2, fixture_loop

from socd.sim import Analytic, Loop, Status, Switching, Tone, harmonic_error


class SimulatorTests(unittest.TestCase):
    def test_state_space_preserves_physical_units(self):
        args = ([[-1e5]], [2e5], [0.5], 0.01)
        named = Loop.from_state_space(*args, delay=1e-6)
        s = 2j * np.pi * 1000
        self.assertAlmostEqual(named.response(1000), (1e5 / (s + 1e5) + 0.01) * np.exp(-s * 1e-6))
        trace = Switching().run(named, 0.5e-6)
        self.assertAlmostEqual(trace.final_state.x[0], -2 * np.expm1(-0.05))
        self.assertIsNone(trace.sample(5e6).output)

    def test_gain_is_derivative_along_same_orbit(self):
        num, den = figure2(4)
        loops = [
            fixture_loop(num.coef, den.coef, 150e-9),
            Loop.from_state_space([[-1e5]], [1e5], [1.0], delay=1e-6),
            Loop.from_zpk([], [-1e5], 1e5, delay=1e-6),
        ]
        for loop in loops:
            for h in (0.23, 0.5, 0.67):
                delta = 1e-5
                (left,), (point,), (right,) = Analytic().solve(loop, [h - delta, h, h + delta])
                expected = 4 * delta / (right.dc_input - left.dc_input)
                np.testing.assert_allclose(point.dc_gain, expected, rtol=1e-7)
        (idle,) = Analytic().solve(loops[-1])
        # Symmetry makes dT/dh zero at idle. Differentiate the RC exponential at fixed T.
        z = 1e5 / (2 * idle.frequency_hz)
        self.assertAlmostEqual(idle.dc_gain, 1 / (z / -np.expm1(-z) - 1), places=10)

    def test_hidden_growing_state_is_not_cancelled(self):
        loop = Loop.from_state_space(np.diag([-1e5, 1e6]), [1e5, 0], [1, 0], delay=1e-6)
        (point,) = Analytic().solve(loop)
        self.assertFalse(point.stable)
        self.assertAlmostEqual(point.spectral_radius, np.exp(1e6 / point.frequency_hz))

    def test_scan_is_per_duty_and_includes_band_edges(self):
        loop = Loop.from_state_space([[0]], [1e6], [1], -1)
        for band in [(250e3, 400e3), (100e3, 250e3)]:
            (point,) = Analytic(frequency_range_hz=band).solve(loop)
            self.assertAlmostEqual(point.frequency_hz, 250e3)
        a, b, c = Analytic(frequency_range_hz=(200e3, 260e3)).solve(loop, [0.5, 0.1, 0.5])
        self.assertFalse(b)
        self.assertEqual(a[0].frequency_hz, c[0].frequency_hz)
        self.assertFalse(Analytic().solve(Loop.from_zpk([], [], 1.0)))

    def test_continuous_drive_and_restart(self):
        tones = (Tone(1000, 0.1), Tone(3000, 0.2, 0.2))
        loops = [
            Loop.from_zpk([], [-1e5], 1e5, delay=1e-6),
            Loop.from_state_space([[-1e5]], [1e5], [1], delay=1e-6),
            Loop.from_ports([[-1e5]], [[1e5, 0]], [[1], [0]], [[0, -1], [0, 1]], delay=1e-6),
        ]
        run = Switching().run
        reference = run(loops[0], 0.001, tones=tones)
        for loop in loops:
            trace = run(loop, 0.001, tones=tones)
            self.assertIs(trace.status, Status.OK)
            self.assertGreater(trace.duty.size, 200)
            wave = trace.sample(1e6)
            drive = sum(
                a.amplitude * np.sin(2 * np.pi * a.frequency_hz * wave.time_s + a.phase_rad) for a in tones
            )
            np.testing.assert_allclose(wave.threshold, drive, atol=1e-12)
            np.testing.assert_allclose(
                trace.switching_times_s, reference.switching_times_s, atol=1e-13, rtol=0
            )
            first = run(loop, 0.00034, tones=tones)
            tail = run(loop, 0.00066, initial=first.final_state)
            np.testing.assert_allclose(
                np.r_[first.switching_times_s, tail.switching_times_s + 0.00034],
                trace.switching_times_s,
                atol=1e-13,
                rtol=0,
            )
        np.testing.assert_allclose(wave.output, drive, atol=1e-12)

    def test_tone_drives_physical_state_between_events(self):
        # The held bridge doesn't affect this integrator. Its input is the continuous tone.
        loop = Loop.from_ports([[0]], [[0, 1]], [[0], [1]], [[0, -1], [0, 0]], delay=1e-6)
        trace = Switching().run(loop, 0.002, drive=2.0, tones=(Tone(1000, 0.3),))
        wave = trace.sample(100e3)
        omega = 2 * np.pi * 1000
        expected = 2 * wave.time_s + 0.3 * (1 - np.cos(omega * wave.time_s)) / omega
        np.testing.assert_allclose(wave.output, expected, atol=1e-14)
        self.assertAlmostEqual(trace.final_state.x.item(), 0.004)

    def test_invalid_models_and_resolutions(self):
        for args in (
            ([1], [1], [1]),
            ([[1, 2]], [1], [1]),
            ([[0]], [1, 2], [1]),
            ([[0]], [1], [1j]),
            ([[0]], [1], [1], np.nan),
        ):
            with self.assertRaises(ValueError):
                Loop.from_state_space(*args)
        for args in (([1, 2], [-1], 1.0), ([], [1j], 2.0), ([], [-1], np.inf)):
            with self.assertRaises(ValueError):
                Loop.from_zpk(*args)
        loop = Loop.from_zpk([], [-1e5], 1e5, delay=1e-6)
        for duty in (0, 1, np.nan, [[0.2, 0.5]]):
            with self.assertRaises(ValueError):
                Analytic().solve(loop, duty)
        for opts in (
            {"frequency_points": 1},
            {"waveform_points": 0},
            {"frequency_rtol": 0},
            {"frequency_range_hz": (1.0, 0.1)},
        ):
            with self.assertRaises(ValueError):
                Analytic(**opts)
        with self.assertRaises(ValueError):
            harmonic_error(loop, 1e6)
        with self.assertRaises(ValueError):
            Tone(-1, 1.0)
