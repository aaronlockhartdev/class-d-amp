import json
import unittest

import numpy as np
from numpy.testing import assert_allclose

from socd.opt import (
    Architecture,
    Objective,
    Plant,
    Problem,
    Space,
    Speaker,
    speaker_loads,
)
from socd.opt.study import _problem, problem_spec


class LoadTests(unittest.TestCase):
    def test_configurable_ratings(self):
        self.assertEqual(len(speaker_loads()), 12)
        self.assertEqual(len(speaker_loads(verification=True)), 88)
        for ratings in ((6.,), (16., 3., 5.5)):
            plants = speaker_loads(ratings, plant=Plant(delay_s=120e-9))
            self.assertEqual({p.load_ohm for p in plants[:-1]}, set(ratings))
            self.assertIsNone(plants[-1].load_ohm)
            self.assertTrue(all(p.delay_s == 120e-9 for p in plants))
            problem = Problem(Space(3), [Objective('thd_db', -130, -60)], plants=plants)
            self.assertEqual(_problem(json.loads(json.dumps(problem_spec(problem)))), problem)
            more = speaker_loads(ratings, verification=True, plant=Plant(delay_s=120e-9))
            self.assertEqual(len(more), len(set(more)))
            self.assertTrue(set(plants) < set(more))
        self.assertEqual(speaker_loads(6, include_open=False), speaker_loads([6])[:-1])
        for bad in ([], [0], [4, 4], [1, np.nan], [False], '8'):
            with self.assertRaises(ValueError):
                speaker_loads(bad)
        for bad in ({'load_ohm': None, 'parallel_rc': (1, 1e-6)}, {'parallel_rc': (-1, 1)},
                    {'speaker': {'coil_h': 1e-3, 'resonance_hz': 80, 'q': 0}}):
            with self.assertRaises(ValueError):
                Plant(**bad)

    def test_impedance_against_independent_equations(self):
        # Check both sides of mechanical resonance, the audio band and the carrier.
        f = np.r_[0, 20, 69, 70, 71, 2e4, 5e5, 2e6]
        s = 2j*np.pi*f
        for loss in (None, 25.):
            speaker = Speaker(.4e-3, 70., 2., .75, 5., loss)
            for rc in (None, (8., 3e-6)):
                plant = Plant(6., speaker=speaker, parallel_rc=rc)
                re, le, rm, lm, cm = speaker.components(6.)
                self.assertEqual(re, 4.5)
                self.assertAlmostEqual(re+rm, 30.)
                self.assertAlmostEqual(1/np.sqrt(lm*cm), 2*np.pi*70)
                self.assertAlmostEqual(rm*np.sqrt(cm/lm), 2.)
                coil = s*le if loss is None else s*le/(1+s*le/loss)
                y = 1/(re + coil + s*lm/(1+s*lm/rm+s**2*lm*cm))
                if rc:
                    y += s*rc[1]/(1+s*rc[0]*rc[1])
                y += s*plant.capacitance_f
                v = np.exp(-s*plant.delay_s)/(1+s*plant.inductance_h*y)
                for family in ('voltage', 'mixed'):
                    space = Space(3, family)
                    x = space.sobol(1, 37)
                    values = space.values(x)
                    for i in range(2):
                        expected = v*(1 + values.get('current', [0, 0])[i]*y)
                        expected += values.get('bridge', [0, 0])[i]*np.exp(-s*plant.delay_s)
                        expected *= ((1 + s/(2*np.pi*values['zero0_hz'][i]))
                                     / (1 + s/(2*np.pi*values['pole0_hz'][i])))
                        assert_allclose(space.decode(x, plant).response(f)[i], expected, rtol=1e-9)
                        amp = space.amplifier(x[i], plant)
                        self.assertEqual(amp.loop.poles.size, space.order + 3 + (rc is not None))
                        assert_allclose(amp.loop.response(f), expected, rtol=1e-9)
                for spec in ('v-r-r', 'vi-r-r@0:0', 'v-r-r+i-r-0'):
                    arch = Architecture(spec)
                    x = arch.sobol(1, 3)
                    assert_allclose(arch.decode(x, plant).response(f)[0],
                                    arch.amplifier(x[0], plant).loop.response(f), rtol=1e-8)

    def test_open_circuit_instability_is_not_loaded_modulation_loss(self):
        space = Space(6)
        x = space.sobol(7, 229)[113:114]
        result = Problem(space, plants=(Plant(), Plant(None))).evaluate(x)
        self.assertTrue(result.feasible.item())
        self.assertGreater(result.diagnostics["max_radius"].item(), 1.)
        self.assertAlmostEqual(result.objectives["stable_modulation"].item(), .9)
        self.assertIs(result.diagnostics["stable_modulation"], result.objectives["stable_modulation"])
        self.assertAlmostEqual(result.diagnostics["stable_power_fraction"].item(), .81)

    def test_open_circuit_is_a_constraint_not_an_objective(self):
        space = Space(3)
        x = [[.5, .5], [.2, .4]]
        alone = Problem(space).evaluate(x)
        combined = Problem(space, plants=(Plant(), Plant(None))).evaluate(x)
        for name, values in alone.objectives.items():
            assert_allclose(combined.objectives[name], values)
        assert_allclose(combined.objectives['idle_spread_hz'], 0.)
        self.assertTrue(alone.feasible.all())
        self.assertEqual(combined.feasible.tolist(), [True, False])
        self.assertGreater(combined.constraints['idle_low'][1], 0.)
        with self.assertRaisesRegex(ValueError, 'nominal'):
            Problem(space, plants=(Plant(None),)).evaluate(x)
