import unittest

import numpy as np

from socd import batch_resp


# LC filter and fbn_example from ac7bc18:JupyterLab/linear_func.ipynb.
NUMERATOR = [0.18, 7.7088e-7, 7.2867168e-13]
DENOMINATOR = [1.0, 1.178868e-5, 5.436534768e-11, 1.009909296e-16, 3.6725052672e-23]
DELAY = 160e-9


class SimulatorTests(unittest.TestCase):
    def test_historical_duty_cycle_sweep(self):
        # Indices 9, 19, …, 49 correspond to duties 0.1, 0.2, …, 0.5.
        result = batch_resp(1000, 50, 300, (1e3, 1e6), (np.array([NUMERATOR]), np.array([DENOMINATOR])), np.array([DELAY]))
        np.testing.assert_allclose(result[2][0, 9::10] / (2 * np.pi),
                                   [233192, 341903, 404756, 438518, 449239], atol=2, rtol=0)

    def test_no_crossing(self):
        _, _, frequency, dc_input, dc_gain, _ = batch_resp(
            50, 5, 100, (1e3, 1e4), (np.array([NUMERATOR]), np.array([DENOMINATOR])), np.array([DELAY])
        )
        self.assertTrue(np.isinf(frequency).all())
        self.assertTrue(np.isnan(dc_input).all())
        self.assertTrue(np.isnan(dc_gain).all())
