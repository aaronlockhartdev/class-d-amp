import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np
from test_simulator import LOOP

from socd.sim import SolverOptions
from socd.sim._backends import BACKENDS, cpu
from socd.sim._backends.cpu.frequency import frequency_metrics
from socd.sim._backends.cpu.harmonics import _edge_grid
from socd.sim._backends.cpu.scan import _prepare


class BackendTests(unittest.TestCase):
    def test_shared_scan_and_stability(self):
        with self.assertRaisesRegex(ValueError, "unknown backend"):
            SolverOptions(backend="missing")

        backend = Mock(wraps=cpu)
        with patch.dict(BACKENDS, probe="probe_backend"), patch.dict(sys.modules, probe_backend=backend):
            settings = SolverOptions(backend="probe", frequency_points=64, harmonics=40)
            LOOP.solve([.4, .5, .6], options=settings)
            result = LOOP.characterize((.4, .6), mode="screen", options=settings)
            self.assertEqual(len(result.branches), 1)
            self.assertEqual(backend.scan.call_count, 2)
            self.assertEqual(backend.stability_arrays.call_count, 2)
            backend.frequency_metrics.assert_called_once()
            for call in backend.scan.call_args_list + backend.stability_arrays.call_args_list:
                self.assertTrue((call.args[1] <= .5).all())
            np.testing.assert_array_equal(backend.scan.call_args_list[0].args[1], [.4, .5])
            self.assertEqual(backend.frequency_metrics.call_args.args[3].item(), result.diagnostics.evaluations)

    def test_delayed_direct_term_in_grid(self):
        # Signed path 1 - 1e6/s, with a direct jump at the delayed edge.
        grid = np.array([100e3, 300e3, 500e3, 700e3])
        duties, delay = np.array([.3, .4, .5, .6, .7]), 1e-6
        args = _prepare(np.array([1e6, -1.], complex), np.array([0., 1.], complex), delay, grid, np.empty(0), 100, 1e-10)
        n = np.arange(1, 101)
        weights = (1 - np.cos(2 * np.pi * duties[:, None] * n)) / n
        edge = _edge_grid(args[6], weights, args[3], grid, delay, duties)
        s = 2j * np.pi * grid[:, None] * n
        dynamic = -1e6 / s * np.exp(-delay * s)
        # Left limits, including coincident edges. Exercise both the unrolled tile and its tail.
        shift = np.array([.1, .3, .5, .7])
        jump = 2. * ((1 - duties[:, None] <= shift + 1e-12).astype(float) - (shift < duties[:, None]))
        expected = np.einsum("fh,dh->df", dynamic.imag, weights) + np.pi / 4 * jump
        np.testing.assert_allclose(edge, expected, atol=1e-12)

    def test_margin_prefilter_keeps_only_in_band_crossover(self):
        pole = 2 * np.pi * 1000
        circuits = (np.array([[pole]]), np.array([[-pole, 1.]]), np.array([0.]))
        f = np.array([[3000., 5000.]])
        _, _, crossover, _ = frequency_metrics(circuits, f, np.full_like(f, 2.), [2], (20, 1000))
        self.assertTrue(np.isnan(crossover[0, 0]))
        self.assertAlmostEqual(crossover[0, 1], np.sqrt(3) * 1000)
