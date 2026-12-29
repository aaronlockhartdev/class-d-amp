import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np

from experiments.reference_loops import NCORE, fixture_loop, reconstructed
from socd import plot
from socd.sim import Amplifier, Distortion, Intermodulation, Loop


@unittest.skipUnless(find_spec("matplotlib"), "requires the plot extra")
class PlotTests(unittest.TestCase):
    def setUp(self):
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
        self.addCleanup(plt.close, "all")

    def test_existing_results_only(self):
        n, d, delay = reconstructed(NCORE)
        loop = fixture_loop(n, d, [delay, 1.01*delay])
        modes = loop.solve([.3, .5])
        check = loop.characterize((.3, .7), mode="screen", target_frequency_hz=5e5)
        f = np.geomspace(10., 1e6)
        response = loop.response(f)
        with patch.object(Loop, "_scan", side_effect=AssertionError):
            with self.assertRaises(ValueError):
                plot.switching_frequency(modes)
            ax = plot.switching_frequency(modes, row=1)
            self.assertEqual(len(ax.lines), 3)
            self.assertIs(plot.switching_frequency(check, row=1, ax=ax), ax)
            np.testing.assert_allclose(ax.lines[-1].get_ydata(), check.sweep.frequency_hz[1])
            self.assertEqual(len(plot.dc_gain(check.sweep, row=0).lines), 1)
            self.assertEqual(len(plot.stability(modes.branches[0]).lines), 2)
            top, bottom = plot.response(f, response, row=1)
            np.testing.assert_allclose(top.lines[0].get_ydata(), 20*np.log10(abs(response[1])))
            bottom.figure.canvas.draw()

    def test_spectrum_and_samples(self):
        pair = Intermodulation(np.array([19e3, 20e3, 18e3]), np.array([[.3, .4, .005]]), np.array([[2, -1]]))
        ax = plot.spectrum(pair, row=0)
        np.testing.assert_allclose(ax.lines[1].get_ydata(), [-40])
        tone = Distortion(np.array([1000, 2000]), np.array([.2, .002]))
        np.testing.assert_allclose(plot.spectrum(tone).lines[1].get_ydata(), [-40])
        amp = Amplifier([[-1e5]], [[1e5, 0]], [[1], [1]], [[0, -1], [0, 0]], 1e-6)
        for circuit in (amp, amp.loop):
            wave = circuit.transient(10e-6).sample(10e6)
            ax = plot.waveform(wave)
            np.testing.assert_equal(ax.lines[0].get_ydata(), wave.bridge)
            ax.figure.canvas.draw()
