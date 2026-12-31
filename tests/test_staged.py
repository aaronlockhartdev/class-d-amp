import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from experiments import challenge, discovery, handoff, staged
from experiments.generation import modes, screen
from experiments.paired_check import GRID, inventory
from experiments.parts import connected, valid_signal_paths
from experiments.parts_plant import RUN, SAFE, C, R, links
from experiments.study import BASE


class StagedTests(unittest.TestCase):
    def test_handoff_keeps_core_and_adds_one_switch_per_pass(self):
        r = handoff.source()
        core = handoff.genes(r)
        original = core.copy()
        np.testing.assert_allclose(challenge.physical(core[None])[0], np.fromstring(r['coordinates'], sep=' '))
        rng = np.random.default_rng(15007)
        first = list(handoff.retrofits(core, rng))
        np.testing.assert_array_equal(core, original)
        active = links(core)[:, 2] != 0
        self.assertTrue((links(np.stack(first))[:, active, 3] == links(core)[active, 3]).all())
        for count, draws in enumerate((first, list(handoff.retrofits(first[-1], rng))), 1):
            a = links(np.stack(draws))
            self.assertTrue(((a[:, :, 2] >= RUN).sum(axis=1) == count).all())
            self.assertTrue((np.isin(a[:, :, :2], (3, 4)).sum(axis=(1, 2)) == 2).all())

    def test_long_discovery_records_only_in_band_cores(self):
        with patch('experiments.graph.tune', side_effect=AssertionError), np.errstate(all='ignore'):
            rows = discovery.search((15007, 'core-1'), visits=4)
        self.assertTrue(all(not r['switches'] and not r['detector_links'] and r['policy'] is None for r in rows))
        pick, = discovery.freeze(rows)
        self.assertGreater(pick['loss'], pick['best_core'])  # The better score misses the carrier window.
        x = np.fromstring(pick['coordinates'], sep=' ')
        self.assertTrue(challenge.in_band(challenge.frequencies(pick['forms'], staged.ARCH, x[None], False))[0])

    def test_all_real_poles_use_complex_event_jacobian(self):
        a = np.diag([-1e5, -2e5])[None]
        modal = modes((a, np.ones((1, 2)), np.eye(2)[None]))
        self.assertTrue(all(np.iscomplexobj(m) for m in modal))
        self.assertEqual(screen(*modal, np.array([100e-9])).shape, (1, 6))
    def test_discovery_cannot_use_detector_or_switches_even_after_handoff(self):
        rng = np.random.default_rng(21)
        for n in range(2, 6):
            cores, full = [], []
            for _ in range(3):
                u, policies, valid = staged.proposals(n, 'discovery', cores, full, rng, rng)
                a = links(u)
                self.assertTrue(np.isin(a[:, :, 2], [0, R, C]).all())
                self.assertFalse(np.isin(a[:, :, :2], [3, 4]).any())
                self.assertTrue(all(policy is None for policy in policies))
                x = u[valid][0]
                self.assertFalse(connected(x))
                self.assertTrue(valid_signal_paths(x, discovery=True))
                for kind in (RUN, SAFE):
                    bad = x.copy()
                    links(bad)[-1] = 1, -1, kind, 3.
                    self.assertFalse(connected(bad, discovery=True))
                before = x.copy()
                y = staged.recovery(x, rng, 0)
                self.assertTrue(connected(y))
                self.assertFalse(connected(y, discovery=True))
                links(y)[0, 3] += 1
                np.testing.assert_array_equal(x, before)
                cores = [staged.Parent((7,), x, None)]
                full = [staged.Parent((8,), y, BASE)]

    def test_discovery_has_no_recovery_or_finalist_path(self):
        with patch('experiments.graph.tune', side_effect=AssertionError), \
                patch('experiments.graph.frequencies', wraps=challenge.frequencies) as calls, np.errstate(all='ignore'):
            row, = staged.evolve((15004, 'staged'), steps=1)
        self.assertTrue(calls.called)
        self.assertTrue(all(not c.args[3] for c in calls.call_args_list))
        self.assertEqual(row['stage'], 'discovery')
        self.assertEqual((row['tested'], row['passed'], row['loss'], row['eligible']), (0, 0, None, '[]'))

    def test_loaded_screen_allows_competitor_not_unresolved(self):
        x = np.zeros((1, 7))
        row = np.array([[1., 1., 1., .8, 500e3, 0.]])
        with patch('experiments.challenge.modal', return_value=()), patch('experiments.challenge.screen', return_value=row):
            self.assertTrue(challenge.frequencies('', staged.ARCH, x, True).all())
            row[0, 5] = 1.
            self.assertFalse(challenge.frequencies('', staged.ARCH, x, True).any())

    def test_inventory_records_multiple_modes_without_disqualification(self):
        safe = Mock()
        branches = [SimpleNamespace(duties=GRID, stable=np.ones_like(GRID, bool), stability_status=np.zeros_like(GRID),
                                    refined_frequency_hz=np.full_like(GRID, hz), spectral_radius=np.full_like(GRID, .7))
                    for hz in (11e3, 500e3)]
        safe.loop.solve.return_value.branches = branches
        safe.solve.return_value = SimpleNamespace(points=[SimpleNamespace(stable=True)]*2, rails=[], unresolved=False)
        self.assertFalse(inventory(safe, 100e-9)[0]['eligible'])
        row, _ = inventory(safe, 100e-9, multimode=True)
        self.assertEqual((row['eligible'], row['max_modes'], row['idle_hz']), (1, 2, 500e3))
        safe.solve.return_value.rails.append(1.)
        self.assertFalse(inventory(safe, 100e-9, multimode=True)[0]['eligible'])
