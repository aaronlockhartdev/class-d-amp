import unittest
from types import SimpleNamespace

import numpy as np

from experiments.active_check import winners
from experiments.active_rc import GBW, components, signature
from experiments.active_report import read
from experiments.carrier import BANDS, circuit, limited, model, start
from experiments.carrier_check import GRID, finalists, trace
from experiments.carrier_report import DATA, summary
from experiments.generation import modes, screen


class CarrierTests(unittest.TestCase):
    def test_carrier_window_is_not_a_duty_limit(self):
        row, _, _ = next(t for t in finalists(DATA/'carrier.csv') if t[0]['arm'] == 'standard-base-800')
        x = np.fromstring(row['coordinates'], sep=' ')
        a, b, c = circuit(row['forms'], 'base', x[None], 4., float(row['trim']))
        system = modes((a, b[:, :, 0], c[:, :, :-2]))
        d = np.array([float(row['delay'])])
        narrow = screen(*system, d)
        wide = screen(*system, d, BANDS[800])
        self.assertEqual(narrow[0, 0], 0)
        self.assertLess(wide[0, 3], 1)
        self.assertGreater(wide[0, 4], 650e3)

    def test_midpoint_and_step(self):
        hz = 800e3*(1-.6*(1-2*GRID)**2)
        branch = SimpleNamespace(duties=GRID, refined_frequency_hz=hz)
        diag = trace(branch, 100e-9)
        self.assertTrue(diag['smooth'])
        self.assertAlmostEqual(diag['pulse_ns']-diag['spare_ns'], 100.)
        hz[33] *= 1.03
        self.assertFalse(trace(branch, 100e-9)['smooth'])
        hz[33:] *= 1.3
        self.assertFalse(trace(branch, 100e-9)['smooth'])

    def test_damper_budget(self):
        x = np.random.default_rng(45).random((100, 3))
        for resonant in (False, True):
            r, c, l = limited(x, resonant)
            for w in 2*np.pi*np.geomspace(20, 20e3, 25):
                self.assertLessEqual(max(4*r/(r*r+(w*l-1/(w*c))**2)), .1+1e-12)

    def test_independent_impedances_and_biquad(self):
        row = next(winners(DATA/'guard-rc.csv'))[0]
        f = row['forms']
        base, *_ = start(row, 'base')
        ind, cap, _ = components(f, base[None])
        for kind in ('sense', 'bridge', 'quad', 'damped', 'zobel', 'light', 'trap'):
            x, *_ = start(row, kind)
            u = x[len(base):]
            a, b, c = circuit(f, kind, x[None], 8.)
            for i, hz in enumerate((1e3, 6e3, 18e3, 40e3, 100e3, 550e3)):
                s = 2j*np.pi*hz
                measured = c[0, :, :-2] @ np.linalg.solve(s*np.eye(len(a[0]))-a[0], b[0, :, 0])
                g = 1/8+1e-4
                plant = 1/(1+(.03+s*ind[0])*(s*cap[0]+g))
                chain = signature(f, base[None], 1/g)[0, i]/plant
                admittance = g+s*cap[0]
                if kind == 'sense':
                    admittance = g+1/(10**(-3+3*u[0])+1/(s*cap[0]))
                if kind in ('damped', 'zobel'):
                    admittance += 1/(10**(1.6*u[-2])+1/(s*10**(-7+1.7*u[-1])))
                if kind in ('light', 'trap'):
                    r, cz, lz = limited(u[None], kind == 'trap')
                    admittance += 1/(r[0]+s*lz[0]+1/(s*cz[0]))
                terminal = 1/(1+(.03+s*ind[0])*admittance)
                error = terminal*chain
                if kind == 'bridge':
                    error += 10**(-5+4*u[1])/(1+s/(2*np.pi*10**(4+2*u[0])))
                if kind in ('quad', 'damped'):
                    # Solve the two minus-node KCL equations in the frequency domain.
                    gain_inv = 1e-5+s/(2*np.pi*GBW)
                    gf = 1+s/(2*np.pi*10**(3+2*u[:2]))
                    den = gf+gain_inv*(gf+5)
                    y2_y1 = -5/den[1]
                    y1 = -5*error/(den[0]-(gf[0]+5)*10**(-3+3*u[2])*y2_y1)
                    error += y1*(y2_y1*10**(-4+5*u[4])-10**(-4+5*u[3]))
                np.testing.assert_allclose(measured, [error, terminal], rtol=1e-8, err_msg=kind)

    def test_smooth_carrier_can_hide_competition(self):
        from experiments.generation_check import OPTIONS

        row, _, _ = next(t for t in finalists(DATA/'limited.csv') if t[0]['arm'] == 'standard-light-1000')
        x = np.fromstring(row['coordinates'], sep=' ')
        # Remove only the series RC output leg; do not refit delay, trim or controller.
        for kind, coords in (('light', x), ('base', x[:-2])):
            amp = model(row['forms'], kind, coords, float(row['delay']), np.inf, float(row['trim']))
            branches = amp.loop.solve(GRID, options=OPTIONS).branches
            fast = max(branches, key=lambda b: b.refined_frequency_hz[-1])
            self.assertTrue(fast.stable.all() and trace(fast, float(row['delay']))['smooth'])
            slow = [b for b in branches if b.refined_frequency_hz[-1] < 40e3 and b.stable.any()]
            self.assertEqual(len(slow), int(kind == 'base'))

    def test_multimode_eligibility_and_recovery(self):
        from experiments.carrier import scores
        from experiments.multimode import paths, trial

        row, _, _ = next(t for t in finalists(DATA/'multimode.csv') if t[0]['arm'] == 'standard-light-1000')
        x = np.fromstring(row['coordinates'], sep=' ')
        args = (row['forms'], 'light', x[None], np.array([float(row['delay'])]), BANDS[1000], True)
        self.assertEqual(scores(*args)[1], 0)  # historical control
        values, count = scores(*args, multimode=True)
        self.assertEqual(count, 1)
        self.assertAlmostEqual(values[0, 0], float(row['score']), places=3)
        idle, models = paths(row, 1., np.inf)
        self.assertGreater(idle.branches[0].refined_frequency_hz.item(), 900e3)
        self.assertGreater(sum(b.stable.item() for b in idle.amp.loop.solve(options=idle.options).branches), 1)
        for path, linger in [('bare', 0), ('lead', 160)]:
            rail, us, _ = trial(idle, models, 1.5, 160, .25, path, linger)
            self.assertTrue(rail)
            self.assertEqual(np.isfinite(us), path == 'lead')
            if path == 'lead':
                self.assertTrue(linger < us <= 300)

    def test_detector_tap_is_independent_of_bypass(self):
        from experiments.detector import PER_US, monitor
        from experiments.multimode import paths

        row, _, _ = next(t for t in finalists(DATA/'multimode.csv') if t[0]['arm'] == 'rated-light-1000')
        idle, inputs = paths(row, 1., 4., sensor='reference')
        _, internal = paths(row, 1., 4., sensor='stage2')
        state = idle.amp.transient(.25/idle.branches[0].refined_frequency_hz.item(),
                                   initial=idle._tone_states[0][0]).final_state
        for path in ('bare', 'lead'):
            a, b = (m[path].transient(5e-6, input_voltage=.4, initial=state) for m in (inputs, internal))
            np.testing.assert_allclose(a.switching_times_s, b.switching_times_s)
            np.testing.assert_allclose(b.sample(4e6).output[0], state.x[4]-.4)
        # A 1.5 pulse trips in one tick. Splitting it must not restart the envelope.
        args = (1., .8, 30.)
        _, events, edges = monitor(inputs, state, [(8*PER_US, 1.5), (40*PER_US, 0.)], *args)
        _, split, other = monitor(inputs, state, [(3*PER_US, 1.5), (5*PER_US, 1.5), (40*PER_US, 0.)], *args)
        self.assertEqual(events, [1, 8*PER_US+int(np.ceil(30*PER_US*np.log(1.5/.8)))])
        self.assertEqual(events, split)
        np.testing.assert_allclose(edges, other, atol=1e-12)

    def test_frozen_replays(self):
        for name, expected in [('carrier', 6), ('connections', 12), ('damping', 8), ('limited', 6)]:
            checks = read(DATA/f'{name}-check.csv')
            picks = [(r, label) for r, label, s in finalists(DATA/f'{name}.csv') if s == 1]
            self.assertEqual(len(picks), expected)
            self.assertEqual(len(checks), expected*9)
            for r, label in picks:
                group = [v for v in checks if v['label'] == label]
                worst, ok = summary(r, group)
                if name == 'carrier' or r['arm'] == 'standard-light-1000':
                    self.assertTrue(ok)
                if r['arm'] == 'standard-light-1000':
                    self.assertLessEqual(max(worst[0]+110, worst[1]+115), 0)
                for v in group:
                    if v['status'] == 'ok':
                        self.assertEqual(len(v['sweep_hz'].split()), len(GRID))
