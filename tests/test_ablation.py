import unittest
from importlib.util import find_spec

import numpy as np

if find_spec('pymoo'):
    from experiments.ablation_report import compare, score, train
    from experiments.convergence import study
    from experiments.dynamic import DATA, predict
    from experiments.formulations import problems, shortlist
    from experiments.stimuli import FAST, TONES


@unittest.skipUnless(find_spec('pymoo'), 'requires the opt extra')
class AblationTests(unittest.TestCase):
    def test_slew_correction_on_saved_front(self):
        p = study(10)
        with np.load(DATA) as data:
            mask = data['group'] == 'late-10-230-cmaes'
            points = data['points'][mask]
            measured = data['db'][mask, 3:].max(axis=1)
        scores = predict(p, points).max(axis=2)
        np.testing.assert_allclose(scores[:, 4], p.evaluate(points).objectives['distortion_db'], atol=1e-7)
        self.assertGreater(abs(scores[:, 0] - measured).max(), 30)
        np.testing.assert_allclose(scores[:, 3], measured, atol=1.5)
        np.testing.assert_allclose(scores[:, 4], measured, atol=.1)
        self.assertEqual(measured.argmin(), scores[:, -1].argmin())
        # The old Hann window leaked over 13 dB into this two-cycle screen.
        bench = p.space.amplifier(points[4], p.plants[0]).at_idle(target_frequency_hz=500e3)
        drive = .5 / abs(bench.response(6000))
        db = [bench.distortion(6000, drive, bandwidth_hz=22000, cycles=n).thd_db for n in (2, 16)]
        self.assertAlmostEqual(db[0], db[1], delta=.05)

    def test_same_initial_population_and_constraints(self):
        variants = problems(3)
        x = variants['gain'].space.sobol(4, 229)
        baseline = variants['estimate'].evaluate(x)
        for name, problem in variants.items():
            r = problem.evaluate(x)
            np.testing.assert_array_equal(r.feasible, baseline.feasible)
            for key, value in r.objectives.items():
                np.testing.assert_allclose(value, baseline.diagnostics[key])
            self.assertIn('audio_gain_db', r.objectives)
            self.assertEqual(len(r.objectives), 1 if name == 'gain' else 2)

    def test_short_front_keeps_equal_budget(self):
        scales = problems(3)['gain'].scales
        picks = shortlist(np.array([[30.], [10.], [50.], [40.]]), scales, count=3)
        np.testing.assert_array_equal(picks, [2, 3, 0])

    def test_omitted_tones_do_not_clip_negative_excess(self):
        rows = []
        for a, b in [(-12, -2), (-4, -6), (-9, -3)]:
            r = {f'{tone}_16': -20 for tone in TONES}
            r.update({'1k_50_16': a, '6k_50_16': b, '1k_50_2': a, '6k_50_8': -15, 'imd_20_2': -30})
            rows.append(r)
        np.testing.assert_array_equal(score(rows, FAST), [-12, -4, -9])
        self.assertEqual(train([rows], 1), (3,))
        self.assertEqual(compare(rows, FAST), (2, 1, -1))
