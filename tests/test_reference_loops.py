"""Plot reconstructions, not manufacturer schematics or measured switching data."""

import unittest

import numpy as np
from numpy.polynomial import Polynomial
from numpy.polynomial.polynomial import polyval
from test_putzeys import BAND, periodic_voltage

from experiments.fit_loops import MAG, errors
from experiments.reference_loops import (
    AES_FIRST,
    AES_SECOND,
    NCORE,
    fixture_loop,
    philips_ucd,
    reconstructed,
)
from socd.sim import SolverOptions, SolveStatus


class ReferenceLoopTests(unittest.TestCase):
    def test_patent_uses_phase_only(self):
        circuit = philips_ucd()
        classic = fixture_loop(*circuit).solve(options=SolverOptions(frequency_range_hz=BAND, harmonics=1))
        exact = fixture_loop(*circuit).solve(options=SolverOptions(frequency_range_hz=BAND, harmonics=400))
        self.assertAlmostEqual(classic.branches[0].frequency_hz.item(), 415_000, delta=500)
        self.assertAlmostEqual(exact.branches[0].frequency_hz.item(), 395_580, delta=2)

    def test_fitted_shapes_and_absolute_idle_loop_gain(self):
        for col, params in enumerate((AES_FIRST, AES_SECOND, NCORE), 1):
            with self.subTest(column=col):
                db, *phases = errors(params, col)
                self.assertLess(np.sqrt(np.mean(db**2)), 0.2)
                for degrees in phases:
                    self.assertLess(np.sqrt(np.mean(degrees**2)), 1.0)
                # The fit discarded the dB offset. Predict it from the local idle gain.
                num, den, delay = reconstructed(params)
                settings = SolverOptions(frequency_range_hz=(100e3, 1e6), frequency_points=100, harmonics=300)
                check = fixture_loop(num, den, delay).characterize((0.1, 0.5), options=settings)
                self.assertTrue(check.full_duty_coverage)
                gain = check.sweep.dc_gain[-1]
                s = 2j * np.pi * 1000 * MAG[0]
                predicted = 20 * np.log10(gain * abs(polyval(s, num) / polyval(s, den)))
                self.assertLess(np.sqrt(np.mean((predicted - MAG[col]) ** 2)), 0.3)

    def test_aes_held_out_modulator_gain(self):
        # Positive halves of Figs. 16 and 20. Neither axis is duty cycle.
        x = [0.1, 0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.92]
        first = [1.002, 1.002, 1.002, 0.994, 0.979, 0.961, 0.935, 0.895, 0.841, 0.775, 0.687, 0.607, 0.521, 0.485]
        second = [1.002, 1.006, 1.013, 1.023, 1.034, 1.034, 1.031, 1.019, 0.987, 0.927, 0.832, 0.712, 0.586, 0.536]
        for params, target in [(AES_FIRST, first), (AES_SECOND, second)]:
            with self.subTest(order=len(params) - 4):
                duties = np.arange(498, 961, 2) / 1000
                settings = SolverOptions(frequency_range_hz=BAND, frequency_points=256, harmonics=400, stability=False)
                result = fixture_loop(*reconstructed(params)).solve(duties, options=settings).branches[0]
                np.testing.assert_array_equal(result.status, SolveStatus.OK)
                gain = result.dc_gain
                normalized_input = result.dc_input * gain[1]  # h=0.5
                self.assertTrue(np.all(np.diff(normalized_input) > 0))
                self.assertGreater(normalized_input[-1], x[-1])
                predicted = np.interp(x, normalized_input, gain / gain[1])
                np.testing.assert_allclose(predicted, target, rtol=0, atol=0.025)

    def test_ncore_two_idle_modes(self):
        circuit = reconstructed(NCORE)
        both = fixture_loop(*circuit).solve(options=SolverOptions(frequency_range_hz=BAND, harmonics=400))
        self.assertEqual(len(both.branches), 3)
        for band, expected in [((15e3, 35e3), 26e3), ((100e3, 1e6), 500e3)]:
            result = fixture_loop(*circuit).solve(options=SolverOptions(frequency_range_hz=band, harmonics=800))
            f = result.branches[0].frequency_hz.item()
            self.assertAlmostEqual(f, expected, delta=0.02 * expected)
            # Verify both crossings with the periodic step response, not another phase scan.
            num, den, delay = circuit
            rise, fall = periodic_voltage(Polynomial(num), Polynomial(den), delay, f, 0.5,
                                          np.array([0, 0.5]))
            self.assertAlmostEqual(rise, fall, delta=1e-7)
