import unittest

import numpy as np

from socd import simulate


# LC filter and fbn_example from ac7bc18:JupyterLab/linear_func.ipynb.
NUMERATOR = [0.18, 7.7088e-7, 7.2867168e-13]
DENOMINATOR = [1.0, 1.178868e-5, 5.436534768e-11, 1.009909296e-16, 3.6725052672e-23]
DELAY = 160e-9
DUTIES = [0.1, 0.2, 0.3, 0.4, 0.5]


class SimulatorTests(unittest.TestCase):
    def test_historical_duty_cycle_sweep(self):
        result = simulate(
            NUMERATOR, DENOMINATOR, DELAY, DUTIES, frequency_range_hz=(1e3, 1e6), harmonics=300
        )
        np.testing.assert_allclose(
            result.frequency_hz, [[233192, 341903, 404756, 438518, 449239]], atol=2, rtol=0
        )
        np.testing.assert_allclose(
            result.dc_input, [[-0.00274, -0.0020093, -0.001337, -0.00066894, 0]], atol=2e-7, rtol=0
        )
        np.testing.assert_allclose(
            result.dc_gain, [[273.75, 285.14, 298.43, 299.17, 298.98]], atol=0.05, rtol=0
        )
        np.testing.assert_allclose(
            result.phase_margin_rad, [[2.63, 2.71, 2.74, 2.76, 2.76]], atol=0.01, rtol=0
        )

    def test_batch_with_and_without_crossing(self):
        result = simulate(
            [NUMERATOR, [0, 0, 0]], DENOMINATOR, DELAY, DUTIES,
            frequency_range_hz=(1e3, 1e6), harmonics=300,
        )
        self.assertEqual(result.frequency_hz.shape, (2, 5))
        self.assertAlmostEqual(result.frequency_hz[0, -1], 449239, delta=2)
        for field in (result.frequency_hz, result.dc_input, result.dc_gain, result.phase_margin_rad):
            self.assertTrue(np.isnan(field[1]).all())

    def test_gain_does_not_bridge_a_missing_crossing(self):
        result = simulate(NUMERATOR, DENOMINATOR, DELAY, DUTIES, frequency_range_hz=(1e3, 4e5))
        np.testing.assert_array_equal(np.isfinite(result.frequency_hz[0]), [1, 1, 0, 0, 0])
        np.testing.assert_array_equal(np.isfinite(result.dc_gain[0]), [1, 0, 0, 0, 0])

    def test_single_duty_has_no_gain(self):
        result = simulate(NUMERATOR, DENOMINATOR, DELAY, 0.5, frequency_range_hz=(1e3, 1e6))
        self.assertEqual(result.frequency_hz.shape, (1, 1))
        self.assertAlmostEqual(result.frequency_hz[0, 0], 449239, delta=2)
        self.assertTrue(np.isnan(result.dc_gain[0, 0]))

    def test_invalid_inputs(self):
        for numerator, denominator, delay, duty in (
            ([1j], [1], 0, 0.5),
            ([1], [0], 0, 0.5),
            ([1, 1], [1], 0, 0.5),
            ([1], [1], -1, 0.5),
            ([1], [1], 0, [0.5, 0.5]),
            ([[1], [2]], [1], [0, 0, 0], 0.5),
        ):
            with self.subTest(numerator=numerator, denominator=denominator, delay=delay, duty=duty):
                with self.assertRaises(ValueError):
                    simulate(numerator, denominator, delay, duty)
