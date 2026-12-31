import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from experiments.reference_loops import (
    AES_FIRST,
    NCORE,
    direct_input,
    fixture_loop,
    reconstructed,
)
from socd.sim import Amplifier, Intermodulation, Loop, SolverOptions


class DistortionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.amp = direct_input(NCORE)
        cls.summary = cls.amp.loop.characterize((.2, .8), target_frequency_hz=500e3)

    def test_reused_idle_and_modal_measurement(self):
        bench = self.amp.at_idle(target_frequency_hz=500e3)
        with patch.object(Loop, 'solve', side_effect=AssertionError('unexpected idle search')):
            drive = .5 / abs(bench.response(6000))
            short = bench.distortion(6000, drive, cycles=2)
            with patch('socd.sim._distortion._diagonal', return_value=None):
                general = replace(bench).distortion(6000, drive, cycles=2)
            np.testing.assert_allclose(short.amplitudes, general.amplitudes, atol=1e-12)
            self.assertAlmostEqual(short.thd_db, -106.62347, delta=.001)
            repeated = bench.distortion(6000, drive, cycles=2)
            np.testing.assert_allclose(short.amplitudes, repeated.amplitudes, atol=1e-13)

    def test_duplicate_measurements_share_idle_and_switching_windows(self):
        from socd.opt import Measurements
        from socd.opt.verify import distortion
        from socd.sim import _distortion, _transient

        bench = self.amp.at_idle(target_frequency_hz=500e3)
        tests = Measurements(thd=((1000., .25), (1000., .25), (1000., .5)), imd_levels=(.2, .2))
        with (patch.object(_transient, '_periodic_state', wraps=_transient._periodic_state) as seed,
              patch.object(_distortion, 'measure', wraps=_distortion.measure) as measure):
            result = distortion(bench, tests)
        self.assertEqual(seed.call_count, 1)
        self.assertEqual(measure.call_count, 3)
        self.assertEqual(result, distortion(bench, replace(tests, thd=tests.thd[1:], imd_levels=(.2,))))

    def test_coherent_periods_follow_the_common_frequency(self):
        bench = self.amp.at_idle(target_frequency_hz=500e3)
        for method, f, peak, periods in (
            (bench.distortion, 1000, .1, 2),
            (bench.distortion, 4000, .1, 2),
            (bench.distortion, 4001, .1, 3),
            (bench.distortion, 6000, .1, 3),
            (bench.distortion, 10000, .1, 5),
            (bench.imd, (19000, 20000), (.1, .1), 2),
        ):
            with self.subTest(f=f):
                auto = method(f, peak)
                fixed = method(f, peak, cycles=periods)
                np.testing.assert_array_equal(auto.amplitudes, fixed.amplitudes)
                self.assertEqual(auto.switching_frequency_hz, fixed.switching_frequency_hz)

    def test_projected_population_matches_direct_fft(self):
        # Exercise threaded carrier sums and shared projections, including unequal tones.
        n, d, delay = reconstructed(NCORE)
        factors = np.linspace(.99, 1.01, 32)
        args = {'mode': 'screen', 'target_frequency_hz': 500e3}
        batch = fixture_loop(n, d, delay*factors).characterize((.1, .9), **args)
        self.assertTrue(batch.converged.all())
        for name, stim in (("estimate_imd", ((17000, 19000), (.2, .25))),
                           ("estimate_distortion", (6000, .5))):
            actual = getattr(batch, name)(*stim).amplitudes
            for row in (0, 15, 31):
                single = fixture_loop(n, d, delay*factors[row]).characterize((.1, .9), **args)
                expected = getattr(single, name)(*stim).amplitudes
                np.testing.assert_allclose(actual[row], expected, rtol=1e-8, atol=1e-15)

    def test_known_quadratic_and_cubic_products(self):
        # Hermite interpolation recovers this polynomial exactly. Set G=0, k=1
        # so the mixed products have the elementary power-series amplitudes.
        sweep = self.summary.sweep
        m = 2*sweep.duties - 1
        q, c = .2, .1
        curve = replace(sweep, dc_input=m + q*m**2 + c*m**3, dc_gain=1/(1 + 2*q*m + 3*c*m**2))
        summary = replace(self.summary, sweep=curve, _feedback=(np.array([[0.]]), np.array([[1.]]), [0]))
        a, b = .3, .1
        # This synthetic memoryless curve has no carrier dynamics.
        with (patch.object(Loop, '_scan', side_effect=AssertionError('unexpected scan')),
              patch('socd.sim._slew.coefficients', return_value=np.zeros((1, m.size, 6)))):
            result = summary.estimate_imd((19000, 20000), (a, b))
        self.assertIsInstance(result, Intermodulation)
        np.testing.assert_array_equal(result.frequency_hz, [19000, 20000, 1000, 18000, 21000, 39000, 58000, 59000])
        np.testing.assert_equal(result.products @ [19000, 20000], result.frequency_hz[2:])
        ab, aab, abb = q*a*b, .75*c*a*a*b, .75*c*a*b*b
        np.testing.assert_allclose(result.amplitudes, [a, b, ab, aab, abb, ab, aab, abb], atol=1e-14)
        self.assertAlmostEqual(result.imd, np.sqrt(2*(ab**2 + aab**2 + abb**2) / (a*a + b*b)))
        self.assertIsNone(result.max_switching_gap_s)
        diff = summary.estimate_imd((19000, 20000), (a, b), bandwidth_hz=1000)
        self.assertAlmostEqual(diff.imd_db, 20*np.log10(ab/np.hypot(a, b)))
        only_second = summary.estimate_distortion(10000, a, bandwidth_hz=20000)
        self.assertAlmostEqual(only_second.thd, .5*q*a)

    def test_linear_reference_filter_and_broadcasting(self):
        # The second state sees only the audio reference, never the bridge.
        amp = Amplifier(np.diag([-1e5, -2e5]), np.diag([1e5, 2e5]), np.eye(2),
                        [[0, -1], [0, 0]], [1e-6, 1.1e-6])
        frequencies = (19000, 20000)
        levels = (.2, .15)
        measured = amp.imd(frequencies, levels, bandwidth_hz=22000, settle_s=.00123)
        expected = levels / abs(1 + 2j*np.pi*np.array(frequencies)/2e5)
        np.testing.assert_allclose(measured.amplitudes[:, :2], np.tile(expected, (2, 1)), atol=1e-12)
        np.testing.assert_allclose(measured.amplitudes[:, 2:], 0, atol=1e-12)
        self.assertEqual(measured.imd.shape, (2,))
        self.assertEqual(measured.max_switching_gap_s.shape, (2,))
        self.assertTrue((measured.switching_frequency_hz > 200e3).all())
        self.assertEqual(amp.distortion(6000, .1, bandwidth_hz=20000).amplitudes.shape, (2, 3))

    def test_dynamic_reference_matches_matrix_replay(self):
        # The reference excites both shared and reference-only poles. Include
        # a complex conjugate pair, command feedthrough and terminal sensing.
        amp = Amplifier([[-1e5, 0, 0], [0, -2e5, 3e5], [0, -3e5, -2e5]],
                        [[1e5, -2e4], [0, 2e5], [0, 0]], [[1, -.1, 0], [1, 0, .2]],
                        [[0, -.7], [0, 0]], 1e-6)
        bench = amp.at_idle()
        self.assertIsNotNone(bench._tone_states[0][1])
        for method, args in [('distortion', (6000, .5)), ('imd', ((19000, 20000), (.2, .2)))]:
            fast = getattr(bench, method)(*args)
            with patch('socd.sim._distortion._diagonal', return_value=None):
                reference = getattr(replace(bench), method)(*args)
            np.testing.assert_allclose(fast.amplitudes, reference.amplitudes, rtol=1e-9, atol=1e-11)

    def test_fast_reference_pole_matches_direct_sinusoidal_drive(self):
        # The matrix integrator cannot span a carrier half-cycle with this
        # 10 ps pole. Its exact sinusoidal gain, however, is known.
        fast = Amplifier(np.diag([-1e5, -1e11]), np.diag([1e5, 1e11]),
                         [[1, -1], [1, 0]], np.zeros((2, 2)), 1e-6)
        direct = Amplifier([[-1e5]], [[1e5, 0]], [[1], [1]], [[0, -1], [0, 0]], 1e-6)
        level = .4 / abs(1 + 2j*np.pi*6000/1e11)
        expected = direct.distortion(6000, level, cycles=16)
        result = fast.distortion(6000, .4, cycles=16)
        np.testing.assert_allclose(result.amplitudes, expected.amplitudes, atol=1e-10)

    def test_close_tones_on_reconstructed_loop(self):
        pair = (19000, 20000)
        target = 500e3
        drive = .2 / abs(self.amp.response(pair, target_frequency_hz=target))
        estimate = self.summary.estimate_imd(pair, (.2, .2), bandwidth_hz=22000)
        measured = self.amp.imd(pair, drive, bandwidth_hz=22000, target_frequency_hz=target)
        np.testing.assert_array_equal(measured.frequency_hz, [19000, 20000, 1000, 18000, 21000])
        np.testing.assert_array_equal(measured.products, [[-1, 1], [2, -1], [-1, 2]])
        np.testing.assert_allclose(measured.amplitudes[:2], .2, atol=1e-5)
        self.assertAlmostEqual(measured.imd_db, -111.11, delta=.1)
        self.assertAlmostEqual(estimate.imd_db, measured.imd_db, delta=.5)
        self.assertLess(measured.max_switching_gap_s, 2e-6)
        with self.assertRaisesRegex(ArithmeticError, 'observed switching rate'):
            self.amp.imd(pair, drive, bandwidth_hz=22000, target_frequency_hz=target, ramp_s=1e-6)

    def test_slew_recovers_deep_null(self):
        amp = direct_input(AES_FIRST)
        pair = (19000, 20000)
        summary = amp.loop.characterize((.2, .8))
        estimate = summary.estimate_imd(pair, (.15, .15), bandwidth_hz=22000)
        drive = .15 / abs(amp.response(pair))
        db = [amp.imd(pair, drive, cycles=n, bandwidth_hz=22000).imd_db for n in (4, 8)]
        self.assertAlmostEqual(db[0], db[1], delta=.02)
        self.assertAlmostEqual(db[1], -122.23, delta=.1)
        self.assertAlmostEqual(estimate.imd_db, db[1], delta=.02)

    def test_low_and_high_tone_sidebands(self):
        # 60 and 7000 Hz have a common period of 50 ms, not 1/60 s.
        f, levels = (60, 7000), (.4, .1)
        drive = levels / abs(self.amp.response(f, target_frequency_hz=500e3))
        estimate = self.summary.estimate_imd(f, levels, order=5, bandwidth_hz=10000)
        measured = self.amp.imd(f, drive, order=5, bandwidth_hz=10000, target_frequency_hz=500e3)
        np.testing.assert_equal(measured.frequency_hz[2:], 7000 + 60*np.array([-4, -3, -2, -1, 1, 2, 3, 4]))
        np.testing.assert_allclose(measured.amplitudes[:2], levels, atol=1e-5)
        self.assertAlmostEqual(measured.imd_db, -110.74, delta=.1)
        self.assertAlmostEqual(estimate.imd_db, measured.imd_db, delta=.3)

    def test_population_matches_individual_spectra_on_ragged_grids(self):
        factors = [1., 1., 1.2]
        n, d, delay = reconstructed(NCORE)
        batch = fixture_loop(n, d, delay*np.array(factors))
        for mode in ("screen", "adaptive"):
            check = batch.characterize((.1, .9), mode=mode, target_frequency_hz=500e3)
            self.assertTrue(check.converged.all())
            if mode == "adaptive":
                self.assertTrue(np.isnan(check.sweep.duties).any())
            for name, args in (("estimate_distortion", (6000., .5)), ("estimate_imd", ((19e3, 20e3), (.2, .2)))):
                actual = getattr(check, name)(*args)
                for row, factor in enumerate(factors):
                    one = fixture_loop(n, d, delay*factor).characterize((.1, .9), mode=mode, target_frequency_hz=500e3)
                    expected = getattr(one, name)(*args)
                    np.testing.assert_allclose(actual.amplitudes[row], expected.amplitudes, rtol=1e-8, atol=1e-15)

    def test_invalid_rows_are_not_silent_successes(self):
        batch = fixture_loop([[1], [0]], [1, 1.5e-6, .5e-12], 300e-9)
        sweep = batch.characterize((.2, .8))
        result = sweep.estimate_imd((19000, 20000), (.2, .2))
        self.assertEqual(result.amplitudes.shape, (2, 8))
        self.assertTrue(np.isfinite(result.imd_db[0]))
        self.assertTrue(np.isnan(result.imd_db[1]))

    def test_invalid_stimuli_and_colliding_lines(self):
        f, v = (19000, 20000), (.2, .2)
        for pair in [(1, 2), (2, 3), (1, np.sqrt(2)), (0, 1000), (2, 2), f[::-1], (1,), (1, np.nan)]:
            with self.subTest(pair=pair), self.assertRaises(ValueError):
                self.amp.imd(pair, v)
        for values in [(.1, 0.), (.2, -.1), np.nan, .1, (1, 2, 3), (.2, np.inf)]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.summary.estimate_imd(f, values)
        for kwargs in ({'bandwidth_hz': 500}, {'order': 1}, {'order': 10}, {'cycles': 1},
                       {'options': SolverOptions(backend='cuda')}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.amp.imd(f, v, **kwargs)
        with self.assertRaises(ValueError):
            self.summary.estimate_imd(f, (.4, .3))
        with self.assertRaises(ValueError):
            self.amp.distortion(11000, .2, bandwidth_hz=20000)
