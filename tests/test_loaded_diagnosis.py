import unittest

import numpy as np

from experiments.loaded_diagnosis import circuit, history
from experiments.loaded_landscape import perturb
from experiments.paired import delays
from experiments.parts import valid_signal_paths
from experiments.study_plant import Corner


class DiagnosisTests(unittest.TestCase):
    def test_undamped_terminal_and_explicit_branch(self):
        for r in history():
            x = np.fromstring(r['coordinates'], sep=' ')
            if r['arm'] == 'restored':
                self.assertTrue(valid_signal_paths(x))
            if r['arm'] != 'undamped':
                continue
            (a, b, _), _, _ = circuit(r, Corner(4.))
            w, z = 2*np.pi*(29e3+14e3*x[0]), 2.5+5*x[1]
            for freq in (20, 6000, 500000):
                s = 2j*np.pi*freq
                expected = 1/(1+(.03+s*z/w)*(.2501+s/(w*z)))
                actual = np.linalg.solve(s*np.eye(len(a[0]))-a[0], b[0, :, 0])[1]
                np.testing.assert_allclose(actual, expected, rtol=1e-8)

    def test_one_physical_value_at_a_time(self):
        def values(x):
            w, z = 2*np.pi*(29e3+14e3*x[0]), 2.5+5*x[1]
            return np.r_[z/w, 1/(z*w), delays(x), 10**x[5:-5:4]]

        x = np.fromstring(next(history())['coordinates'], sep=' ')
        base = values(x)
        for name, sign, y in perturb(x):
            change = values(y)/base-1
            self.assertEqual(np.count_nonzero(abs(change) > 1e-10), int(name != 'base'))
            self.assertAlmostEqual(change.sum(), sign*.01)
