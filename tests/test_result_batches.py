import unittest

import numpy as np
from reference_loops import NCORE, fixture_loop, reconstructed

from socd.analysis import (
    Branch,
    Distortion,
    DistortionBatch,
    DistortionModel,
    ModeCheck,
    ModeCheckBatch,
    check_mode,
    measure_imd,
    measure_spectrum,
    measure_thd,
)
from socd.sim import (
    Analytic,
    CycleBatch,
    Loop,
    Status,
    Switching,
    Tone,
    Trace,
    TraceBatch,
)


class BatchResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loop = Loop.from_ports(
            [[-2e6, 0], [1e6, -1e6]], [[2e6, 0], [0, 0]], [[0, 1], [0, 0]], [[0, -1], [1, 0]], delay=300e-9
        )
        cls.duties = np.linspace(0.2, 0.8, 17)
        cls.cycles = [c for (c,) in Analytic().solve(cls.loop, cls.duties)]
        cls.branch = Branch(cls.cycles)
        cls.model = DistortionModel(cls.branch)
        cls.traces = Switching().run(
            [cls.loop] * 2,
            0.006,
            initial=[cls.cycles[8]] * 2,
            tones_by_row=[(Tone(f, 0.25),) for f in (1000, 5000)],
        )

    def test_circuit_and_duty_axes(self):
        second = fixture_loop(*reconstructed(NCORE))
        engine = Analytic()
        rows = engine.solve([self.loop, second], [0.5, 0.5])
        self.assertIsInstance(rows, CycleBatch)
        self.assertEqual(rows.shape, (2, 2))
        np.testing.assert_array_equal(rows.count, [[1, 1], [3, 3]])
        self.assertEqual(len(rows[1, 0]), 3)
        self.assertEqual(rows[0, 1], rows[0][1])
        np.testing.assert_array_equal(rows[::-1, 0].count, [3, 1])
        self.assertEqual(engine.solve([self.loop]).shape, (1,))
        self.assertEqual(engine.solve(self.loop, [0.5]).shape, (1,))
        self.assertEqual(engine.solve([self.loop], [0.5]).shape, (1, 1))
        self.assertEqual(Analytic(frequency_range_hz=(1e3, 2e3)).solve([self.loop])[0], ())

    def test_trace_and_mode_indexing(self):
        traces = self.traces
        self.assertIsInstance(traces, TraceBatch)
        self.assertIsInstance(traces[0], Trace)
        self.assertEqual(traces[:1].shape, (1,))
        np.testing.assert_array_equal(traces.status, [Status.OK] * 2)
        for name in (
            "sensitive",
            "matrix_retry",
            "sensitivity_gain",
            "numerically_uncertain",
            "timing_uncertainty_s",
        ):
            np.testing.assert_array_equal(getattr(traces, name), [getattr(t, name) for t in traces])
        f = [0, 1000, 2000]
        np.testing.assert_allclose(
            measure_spectrum(traces[::-1], f), [measure_spectrum(t, f) for t in reversed(traces)]
        )
        failed = Switching(max_events=1).run(self.loop, 0.001, tones=[Tone(1000, 0.25)])
        rows = [traces[0], failed]
        modes = check_mode(rows, self.branch)
        self.assertIsInstance(modes, ModeCheckBatch)
        self.assertIsInstance(modes[1], ModeCheck)
        self.assertTrue(np.isnan(modes.median_frequency_hz[1]))
        self.assertIsNone(modes[1].median_frequency_hz)
        result = measure_thd(rows, self.branch, signal="bridge")
        np.testing.assert_array_equal(result.valid, [True, False])
        np.testing.assert_array_equal(result.mode.on_branch, modes.on_branch)
        self.assertIs(result[1].status, Status.EVENT_LIMIT)
        self.assertTrue(np.isnan(result.db[1]))
        self.assertEqual(result[1].reason, "incomplete")

    def test_drive_prediction_and_variable_harmonics(self):
        predicted = self.model.predict_thd([1000, 5000], drive=0.25, bandwidth_hz=22000)
        measured = measure_thd(self.traces, self.branch, signal="bridge", start_s=0.002, bandwidth_hz=22000)
        self.assertEqual((predicted.method, measured.method), ("predicted", "measured"))
        for results in (predicted, measured):
            self.assertIsInstance(results, DistortionBatch)
            self.assertIsInstance(results[-1], Distortion)
            self.assertEqual(results.signal, "bridge")
            self.assertTrue(np.isnan(results.amplitudes[1, 4]))
            self.assertEqual(len(results[1].amplitudes), 4)
            np.testing.assert_allclose(results.db, [r.db for r in results])
        np.testing.assert_allclose(predicted.amplitudes[:, 0], measured.amplitudes[:, 0], atol=2e-6)
        np.testing.assert_allclose(predicted.db, measured.db, atol=0.1)
        self.assertAlmostEqual(predicted[0].amplitudes[0], 0.19106559, delta=1e-6)
        self.assertAlmostEqual(self.model.predict_thd(1000, modulation=0.25).amplitudes[0], 0.25)

    def test_broadcast_and_out_of_range(self):
        grid = self.model.predict_thd(np.array([1000, 2000])[:, None], drive=[0.1, 0.2, 4])
        self.assertEqual(grid.shape, (2, 3))
        self.assertEqual(grid[1, 2].reason, "modulation_range")
        self.assertTrue(np.isnan(grid.db[:, 2]).all())
        np.testing.assert_allclose(grid[grid.valid].db, grid.db[grid.valid])
        self.assertAlmostEqual(grid.db[1, 0], self.model.predict_thd(2000, drive=0.1).db)
        for options in ({}, {"drive": 0.25, "modulation": 0.2}):
            with self.assertRaises(ValueError):
                self.model.predict_thd(1000, **options)

    def test_two_tones_through_dynamic_input_port(self):
        loop = Loop.from_ports(
            [[-2e6, 0], [1e6, -1e6]],
            [[2e6, -1e6], [0, 0]],
            [[0, 1], [0, 0]],
            [[0, -0.2], [1, 0]],
            delay=300e-9,
        )
        cycles = [c for (c,) in Analytic().solve(loop, self.duties)]
        model = DistortionModel(Branch(cycles))
        frequencies = [[19000, 20000], [18000, 19000]]
        estimates = model.predict_imd(frequencies, drive=[0.2, 0.2], bandwidth_hz=22000)
        traces = Switching().run(
            [loop] * 2,
            0.006,
            initial=[cycles[8]] * 2,
            tones_by_row=[[Tone(f, 0.2) for f in pair] for pair in frequencies],
        )
        actual = measure_imd(traces, model.branch, start_s=0.002, signal="bridge", bandwidth_hz=22000)
        np.testing.assert_allclose(estimates.amplitudes[:, :2], actual.amplitudes[:, :2], atol=2e-6)
        np.testing.assert_allclose(estimates.db, actual.db, atol=0.1)
        np.testing.assert_array_equal(estimates[1].products, [[-1, 1], [2, -1], [-1, 2]])
        self.assertAlmostEqual(actual[1].ratio, actual.ratio[1])
