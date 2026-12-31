import os
import unittest
from functools import partial
from unittest.mock import patch

import numpy as np

from socd.analysis import (
    DistortionBatch,
    DistortionModel,
    check_mode,
    measure_imd,
    measure_spectrum,
    measure_thd,
    spectrum,
    thd_sweep,
)
from socd.execution import Batch, Scheduler
from socd.execution.calibration import Plan
from socd.sim import Analytic, CycleBatch, Loop, Switching, Tone, TraceBatch, _cpu


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loops = [
            Loop.from_ports([[-a]], [[a, 0]], [[1], [b]], [[0, -1], [0.1, -0.2]], delay=1e-6)
            for a, b in [(1e5, 1.0), (1.2e5, 0.7)]
        ]
        cls.band = (2e5, 3e5)
        cls.seeds = [Analytic().solve(loop)[0] for loop in cls.loops]

    def test_grouped_output_with_independent_windows(self):
        rows = Switching().run(
            self.loops * 20,
            0.003,
            initial=self.seeds * 20,
            tones_by_row=[(Tone(1000 + i * 30, 0.07, 0.3),) for i in range(40)],
        )
        start = np.linspace(0.0001, 0.001, len(rows))
        f = [1000, 0, 2040.5, -1000, 1000]
        for signal in ("output", "drive", "bridge"):
            actual = measure_spectrum(rows, f, signal=signal, start_s=start)
            for i in (0, 13, 38, 39):
                expected = measure_spectrum(rows[i], f, signal=signal, start_s=start[i])
                np.testing.assert_allclose(expected, actual[i], atol=1e-13)
        with self.assertRaises(ValueError):
            measure_spectrum(rows, f, start_s=[0, 0.001])

    def test_sweep_per_circuit_and_bandwidth(self):
        hz = [5000, 1500, 1000, 1500]
        opts = {"settle_s": 0.001, "bandwidth_hz": 22000}
        grid = thd_sweep(self.loops, hz, 0.03, self.band, initial=self.seeds, **opts)
        self.assertEqual(grid.shape, (2, 4))
        self.assertTrue(grid.valid.all())
        for i, loop in enumerate(self.loops):
            result = thd_sweep(loop, hz, 0.03, self.band, initial=self.seeds[i], **opts)
            np.testing.assert_allclose(grid.db[i], result.db, atol=1e-8)

    def test_prediction_fft_groups_and_invalid_rows(self):
        cycles = [row[0] for row in Analytic().solve(self.loops[0], np.linspace(0.2, 0.8, 17))]
        model = DistortionModel(cycles)
        hz = np.array([[19000, 20000], [18000, 19000], [1000, 20000]])
        amp = np.array([[[0.01, 0.01]], [[0.1, 0.12]], [[2, 2]]])
        result = model.predict_imd(hz, drive=amp, bandwidth_hz=22000)
        self.assertEqual(result.shape, (3, 3))
        self.assertFalse(result.valid[2].any())
        for i, j in np.ndindex((2, 3)):
            r = model.predict_imd(hz[j], drive=amp[i, 0], bandwidth_hz=22000)
            np.testing.assert_allclose(result[i, j].amplitudes, r.amplitudes, atol=1e-13)
            np.testing.assert_array_equal(result[i, j].products, r.products)

    def test_scheduler_recombines_batch_types_and_validates_analysis(self):
        loops = self.loops * 3
        scheduler = Scheduler(["cpu", "cuda:0"])
        opts = {"duration": 0.003, "initial": self.seeds * 3, "tones": [Tone(1000, 0.03)]}

        def score(rows):
            self.assertIsInstance(rows, TraceBatch)
            return measure_thd(rows, self.band, start_s=0.001)

        jobs = [
            Batch(Analytic(), loops, duty=[0.4, 0.5]),
            Batch(Switching(), loops, **opts),
            Batch(Switching(), loops, analyze=score, **opts),
            Batch(Switching(), loops, analyze=partial(check_mode, frequency_range_hz=self.band), **opts),
            Batch(Switching(), loops, analyze=partial(measure_spectrum, frequencies_hz=[1000]), **opts),
        ]
        with (
            patch("socd.sim.switching.backend", return_value=_cpu),
            patch("socd.sim.analytic.backend", return_value=_cpu),
            patch("socd.execution.scheduler.benchmark", return_value={Plan(((3, 3),) * 5): 1.0}),
        ):
            scheduler.calibrate_mixed(jobs, repeats=1)
            cycles, rows, results, modes, values = scheduler.run_mixed(jobs)
        self.assertIsInstance(cycles, CycleBatch)
        self.assertEqual(cycles.shape, (6, 2))
        self.assertIsInstance(rows, TraceBatch)
        self.assertIsInstance(results, DistortionBatch)
        self.assertTrue(modes.in_band.all())
        np.testing.assert_allclose(values, measure_spectrum(rows, [1000]))
        np.testing.assert_allclose(results.db, score(rows).db)
        with self.assertRaisesRegex(ValueError, "one result"):
            Scheduler(["cpu"]).run(Analytic(), loops, analyze=lambda rows: [])

    @unittest.skipUnless(os.getenv("SOCD_TEST_CUDA") == "1", "requires CUDA")
    def test_device_reduction_with_pending_toggles_reordering_and_dc(self):
        loops = self.loops * 4
        opts = {"initial": self.seeds * 4, "tones": [Tone(19000, 0.03), Tone(20000, 0.04)]}
        rows = Switching(backend="cuda:0").run(loops, 0.003, **opts)[[5, 0, 4, 5]]
        hz = [0, -1234, 2040.5, 19000, 20000, 0]
        starts = np.array([0, 1e-6, 0.0005, 0.001])
        with patch.object(spectrum, "_integrate", side_effect=AssertionError("unexpected CPU reduction")):
            lines = measure_spectrum(rows, hz, start_s=starts, signal="output")
            imd = measure_imd(rows, self.band, start_s=0.001, bandwidth_hz=22000)
        host = list(rows)
        np.testing.assert_allclose(
            lines, measure_spectrum(host, hz, start_s=starts, signal="output"), atol=2e-13
        )
        self.assertTrue(imd.valid.all())
        np.testing.assert_allclose(
            imd.amplitudes,
            measure_imd(host, self.band, start_s=0.001, bandwidth_hz=22000).amplitudes,
            atol=2e-13,
        )
