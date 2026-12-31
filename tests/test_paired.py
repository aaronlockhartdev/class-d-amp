import unittest
from pathlib import Path

import numpy as np

from experiments.active_rc import GBW, components
from experiments.paired import ARCH, amp, build, delays, handoff
from experiments.paired_check import inventory, picks, transient

DATA = Path(__file__).resolve().parents[1]/'experiments'/'data'


class PairedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = picks(DATA/'paired.csv')

    def test_switched_feedback_matches_kcl(self):
        for forms in ('LFLL', 'LFF'):
            r = self.rows[forms+'-down-same']
            x = np.fromstring(r['coordinates'], sep=' ')[None]
            _, _, parts = components(forms, x[:, :-5])
            # Independently solve the small-signal compensated path from the terminal.
            for hz in (1000., 40e3, 900e3):
                s = 2j*np.pi*hz
                gain = 1.
                for j, (form, (rf, rg, cap, _)) in enumerate(zip(forms, parts, strict=True)):
                    gf = 1/(rf*10**(1.5*x[0, -2]-1)) if not j else 1/rf+10**(-1.7-2*x[0, -1])
                    if form == 'F':
                        gf = gf + s*cap
                    gg = 1/rg if form == 'F' else 1/(rg+1/(s*cap))
                    gain *= 1/(gf/(gf+gg)+1e-5+s/(2*np.pi*GBW))
                a, b, c = build(forms, 'same', x, 4., True)
                resp = c[0, :, :-2] @ np.linalg.solve(s*np.eye(len(a[0]))-a[0], b[0, :, 0])
                np.testing.assert_allclose(resp[0]/resp[1], gain, rtol=1e-9)

    def test_control_and_auxiliary_channels(self):
        r = self.rows['LFF-control-nested']
        x = np.fromstring(r['coordinates'], sep=' ')
        x[-2:] = x[2:4]  # independent copy of the first stage, always running
        for recovery in (False, True):
            expected = build('LFF', 'nested', x[None], 8., recovery)
            for arch in ARCH if not recovery else ('independent',):
                a, b, c = build('LFF', arch, x[None], 8., recovery)
                n = len(expected[0][0])
                np.testing.assert_allclose(a[:, :n, :n], expected[0])
                np.testing.assert_allclose(b[:, :n], expected[1])
                if arch == 'independent':
                    np.testing.assert_allclose(a[:, :n, n:], 0.)
                    np.testing.assert_allclose(a[:, -2:, -2:], a[:, 2:4, 2:4])
                    self.assertEqual(c[0, 0, -4 if recovery else 6], 1.)
                else:
                    np.testing.assert_allclose(c, expected[2])

    def test_short_final_segment_is_not_a_new_command(self):
        r = self.rows['LFLL-down-same']
        x = np.fromstring(r['coordinates'], sep=' ')
        safe = amp('LFLL', 'same', x, 4., True, float(r['trim']), mask=6)
        solutions = safe.solve(0.)
        pt, = [p for p in solutions.points if p.stable]
        # 0.1 us past a segmentation boundary cannot contain five decisions.
        trace = transient(safe, pt.state, 64.1, 0.)
        result = solutions.classify(trace, target_frequency_hz=pt.frequency_hz)
        self.assertEqual(result.outcome.name, 'TARGET')

    def test_all_switches_removed_restores_nominal(self):
        r = self.rows['LFF-down-same']
        x = np.fromstring(r['coordinates'], sep=' ')[None]
        normal = build('LFF', 'same', x, 4., False)
        unchanged = build('LFF', 'same', x, 4., True, mask=0)
        for a, b in zip(normal, unchanged, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_recovery_gate_is_not_the_nominal_gate(self):
        r = self.rows['LFLL-down-same']
        x = np.fromstring(r['coordinates'], sep=' ')
        normal, safe = (amp('LFLL', 'same', x, np.inf, flag, float(r['trim'])) for flag in (False, True))
        self.assertGreater(sum(p.stable for p in normal.solve(0.).points), 1)
        row, _ = inventory(safe, delays(x))
        self.assertEqual(row['eligible'], 1)
        self.assertEqual(row['max_modes'], 1)
        _, us, peak = handoff('LFLL', 'same', x)
        self.assertAlmostEqual(us, float(r['us']), places=2)
        self.assertAlmostEqual(peak, float(r['peak']), places=4)
