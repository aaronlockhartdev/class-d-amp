import json
import unittest
from unittest.mock import patch

import numpy as np

from experiments import evolution, islands


class IslandTests(unittest.TestCase):
    def test_families_are_disjoint_and_keep_protected_turns(self):
        def passing(seed, f, arm, arch, step, u, policies, pool, rng, sigs, *, trace, valid, trial):
            loss = 10. if step == 1 else 30.
            i = np.flatnonzero(valid)[0]
            p = (loss, np.full(3, 500e3), u[i], policies[i])
            trace.features[i] = np.zeros(9)
            trace.metrics[i] = np.full(9, loss)
            trace.result(i, p, (0, 0, 1.))
            pool.append(p)
            return {'loss': loss}

        with patch.object(evolution, 'batch', side_effect=passing):
            rows = evolution.evolve((14001, 'range'), steps=64, families=True)
        self.assertEqual([r['island'] for r in rows[:48]], [0, 1, 2, 3]*12)
        visits = np.bincount([r['island'] for r in rows])
        self.assertGreater(visits[1], visits[0])
        self.assertTrue((visits > 12).all())
        for step, row in enumerate(rows):
            for item in row['lineage'].split():
                for parent in item.split(':')[:2]:
                    if parent != '-':
                        source = int(parent)//evolution.DRAWS
                        self.assertLess(source, step)
                        self.assertEqual(rows[source]['island'], row['island'])

    def test_young_or_missing_families_delay_competition(self):
        teams = [islands.Island(i) for i in range(4)]
        for team in teams:
            team.visits = 12
            team.best = 10.-team.index
        teams[0].first = teams[1].first = 1
        teams[2].first = 7
        self.assertIs(islands.allocate(teams, 49), teams[0])
        teams[2].visits += 1
        self.assertIs(islands.allocate(teams, 51), teams[2])

    def test_partial_carriers_can_breed_but_not_win(self):
        def partial(seed, f, arm, arch, step, u, policies, pool, rng, sigs, *, trace, valid, trial):
            self.assertEqual(pool, [])
            hz = np.zeros((len(u), 3))
            hz[valid, 0] = 500e3
            trial.carriers(hz)
            return {'loss': None}

        with patch.object(evolution, 'batch', side_effect=partial):
            rows = evolution.evolve((14001, 'recovery'), steps=8, families=True)
        for r in rows:
            self.assertGreater(r['nursery'], 0)
            self.assertFalse(json.loads(r['eligible']))
            self.assertIsNone(r['winner'])
        self.assertTrue(any(not s.startswith('-:') for s in rows[4]['lineage'].split()))

    def test_disagreement_requires_switched_value_or_rejection(self):
        t = islands.Trial()
        m = np.array([[0., -91., -129., -97., 35., 38., .001, 2., 1.]]*3)
        m[2, 0] = np.inf
        ids = np.array([2, 4, 6])
        x = np.zeros((7, 1))
        with patch.object(islands, 'refined', return_value=np.array([[-92., -77., -96.]]*2)):
            t.refine('AA', 'net:loaded', x, ids, m)
        np.testing.assert_array_equal(m[0, 1:4], [-91., -77., -96.])
        self.assertTrue(np.isinf(m[2, 0]))
        self.assertEqual(t.ranks[6][0], 6)
        loss = m[0, 0]
        with patch.object(islands, 'switched', side_effect=[[-73.], ArithmeticError]) as replay:
            self.assertTrue(t.verify('AA', 'net:loaded', x[2], 2, m[0]))
            np.testing.assert_array_equal(replay.call_args.args[-1], [False, True, False])
            self.assertEqual(m[0, 2], -73.)
            self.assertGreater(m[0, 0], loss)
            self.assertFalse(t.verify('AA', 'net:loaded', x[4], 4, m[1]))
            self.assertNotIn(4, t.ranks)
        self.assertEqual((t.checked, t.replays, t.failed), (2, 2, 1))
