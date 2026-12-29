import unittest
from unittest.mock import patch

import numpy as np

from experiments.reference_loops import NCORE, direct_input, fixture_loop
from socd.sim import Amplifier, Loop, SolverOptions


def rc(output=(1., 0., 0.), delay=1e-6):
    c, du, dr = output
    return Amplifier([[-1e5]], [[1e5, 0]], [[1], [c]], [[0, -1], [du, dr]], delay)


class AmplifierTests(unittest.TestCase):
    def test_explicit_ports_and_autonomous_boundary(self):
        for loop in (Loop([[-1e5]], [1e5], [1], delay=1e-6),
                     fixture_loop([1], [1, 1e-5], 1e-6), Loop.from_zpk([], [-1e5], 1e5, 1e-6)):
            with self.assertRaises(TypeError):
                loop.solve(input_voltage=0.)
            with self.assertRaises(TypeError):
                loop.transient(1e-5, input_voltage=0.)
            self.assertFalse(hasattr(loop, 'recovery'))
            wave = loop.transient(1e-5, threshold=.1).sample(1e6)
            self.assertIsNone(wave.output)
            self.assertIsNone(wave.input_voltage)
        for b, c, d in (([1], [[1], [0]], np.eye(2)), ([[1, 0]], [1], np.eye(2)),
                        ([[1, 0]], [[1], [0]], [0, -1]), ([[1, np.nan]], [[1], [0]], np.eye(2))):
            with self.assertRaises(ValueError):
                Amplifier([[-1]], b, c, d)
        self.assertFalse(hasattr(Amplifier, 'from_tf'))
        self.assertFalse(hasattr(Amplifier, 'from_zpk'))

    def test_shared_states_and_batched_wiring(self):
        # Same loop, different input gains and different observation points.
        a = np.array([[-1e5]])
        b = np.array([[1e5, 0.]])
        c = np.array([[[1.], [1.]], [[1.], [0.]]])
        d = np.array([[[0., -1.], [0., 0.]], [[0., -2.], [1., .5]]])
        amp = Amplifier(a, b, c, d, 1e-6)
        for matrix in (a, b, c, d):
            matrix[:] = np.nan
        first, second = amp.loop.solve().branches
        np.testing.assert_equal(first.frequency_hz, second.frequency_hz)
        np.testing.assert_equal(first.spectral_radius, second.spectral_radius)
        self.assertEqual(first.multipliers.shape, (1, 0))
        runs = amp.transient(100e-6, input_voltage=.2)
        self.assertGreater(runs[1].duty[-1], runs[0].duty[-1])
        x, y = [t.sample(1e6) for t in runs]
        np.testing.assert_allclose(x.output, x.feedback)
        np.testing.assert_allclose(y.output, y.bridge + .1)
        self.assertEqual(amp.response([100, 200, 300]).shape, (2, 3))
        self.assertEqual(rc(delay=[1e-6]).response(1000).shape, (1,))
        self.assertEqual(rc(delay=[1e-6]).distortion(2000, .2, cycles=2).amplitudes.shape, (1, 5))

    def test_averaged_response(self):
        amp = rc((2., .5, 3.))
        k = 1 / amp.loop.solve().branches[0].dc_gain.item()
        f = np.array([0., 1000., 10000.])
        s = 2j*np.pi*f
        g = 1 / (1 + s*1e-5)
        expected = 3 + (2*g + .5) / (g + k*np.exp(s*1e-6))
        np.testing.assert_allclose(amp.response(f), expected)
        integrator = Amplifier([[0]], [[1e6, -1e6]], [[1], [0]], [[-1, 0], [1, 0]])
        self.assertAlmostEqual(integrator.response(0), 1.)
        with self.assertRaises(ValueError):
            amp.response(200e3)

    def test_tone_measurement_uses_output_not_bridge(self):
        direct = rc((0., 0., 2.)).distortion(3000, .125)
        np.testing.assert_allclose(direct.amplitudes, [.25, 0, 0, 0, 0], atol=1e-12)
        bridge = rc((0., 1., 0.)).distortion(1000, .25)
        filtered = rc().distortion(1000, .25)
        gain = abs(1 / (1 + 2j*np.pi*filtered.frequency_hz*1e-5))
        np.testing.assert_allclose(filtered.amplitudes, gain*bridge.amplitudes, atol=1e-9)

    def test_estimate_skips_bad_rows(self):
        batch = fixture_loop([[1], [0]], [1, 1.5e-6, .5e-12], 300e-9)
        prediction = batch.characterize((.2, .8)).estimate_distortion(1000, .25)
        self.assertEqual(prediction.amplitudes.shape, (2, 5))
        self.assertAlmostEqual(prediction.thd_db[0], -57.77, delta=.01)
        self.assertTrue(np.isnan(prediction.thd_db[1]))

    def test_prediction_and_driven_tone(self):
        amp = direct_input(NCORE)
        with self.assertRaisesRegex(ValueError, 'target_frequency_hz'):
            amp.response(6000)
        with self.assertRaisesRegex(ValueError, 'not stable'):
            amp.response(6000, target_frequency_hz=68e3)
        result = amp.loop.characterize((.13, .87), target_frequency_hz=500e3)
        with patch.object(Loop, '_scan', side_effect=AssertionError('unexpected scan')):
            estimate = result.estimate_distortion(6000, .5)
        self.assertAlmostEqual(estimate.thd_db, -106.625, delta=.01)
        voltage = .5 / abs(amp.response(6000, target_frequency_hz=500e3))
        measured = amp.distortion(6000, voltage, target_frequency_hz=500e3)
        self.assertAlmostEqual(measured.amplitudes[0], .5, delta=2e-4)
        self.assertAlmostEqual(measured.thd_db, -106.63, delta=.25)
        self.assertAlmostEqual(measured.switching_frequency_hz, 455500, delta=2000)
        with self.assertRaises(ValueError):
            result.estimate_distortion(6000, .9)
        with self.assertRaises(ValueError):
            amp.distortion(1000, .1, cycles=1)
        with self.assertRaises(ValueError):
            amp.distortion(1000, .1, options=SolverOptions(backend='cuda'))
