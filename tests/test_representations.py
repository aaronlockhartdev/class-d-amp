import csv
import gzip
import json
import unittest
from collections import defaultdict
from importlib.util import find_spec
from itertools import pairwise
from pathlib import Path

import numpy as np

if find_spec('pymoo'):
    from experiments import (
        cascade_search,
        clip_release,
        decomposition,
        deviation,
        distributed_input,
        exchange,
        exchange_validation,
        frontier,
        global_depth,
        global_pilot,
        handover,
        impedance,
        input_synthesis,
        joint_filter,
        moving_recovery,
        physical,
        pilot_fidelity,
        robust_search,
        robustness,
        settling,
        single_depth,
        speakers,
        stage1,
        stage1_validation,
        switching_range,
    )
    from experiments.representations import FAMILIES, ORDERS, SEEDS, space, verified


@unittest.skipUnless(find_spec('pymoo'), 'requires the opt extra')
class RepresentationTests(unittest.TestCase):
    def test_pilot_shortlist_keeps_nominal_unknowns_and_both_extrema(self):
        train, unseen, stress = global_pilot.envelope()
        self.assertEqual((len(train), len(unseen), len(stress)), (9, 100, 38))
        self.assertEqual(train[0].load_ohm, 4.)
        self.assertTrue(all(p.load_ohm == 2 for p in stress))
        scores = [(-120, -120), (-108, -120), (-120, -110), (-119, -118), (np.nan, -130)]
        group = [{'plant': str(i), 'pred_thd': t, 'pred_imd': m} for i, (t, m) in enumerate(scores)]
        chosen = pilot_fidelity.shortlist(group, 1)
        self.assertEqual([r['plant'] for r in chosen], ['0', '1', '2', '4'])
        np.testing.assert_allclose(pilot_fidelity.score(chosen, predicted=True), [-5, 2, 5, np.nan])

    def test_joint_filter_preserves_load_and_scales_relative_tolerances(self):
        j = joint_filter
        plant = next(speakers.holdout((4.,), seed=1460))
        l_h, c_f = j.components(j.F0, j.Z0)
        np.testing.assert_allclose([l_h, c_f], [30e-6, 680e-9])
        tuned = j.retune(plant, *j.components(j.F0, j.Z0/2))
        self.assertEqual(tuned.speaker, plant.speaker)
        self.assertEqual(tuned.delay_s, plant.delay_s)
        np.testing.assert_allclose([tuned.inductance_h, tuned.capacitance_f],
                                   [plant.inductance_h/2, plant.capacitance_f*2])
        spec = j.problem('current', (plant,), .84)
        np.testing.assert_allclose(spec.requirements.stability_duty_range, [.08, .92])
        self.assertEqual(spec.requirements.stability_duty_range, spec.requirements.characterization_duty_range)
        with self.assertRaises(ValueError):
            j.problem('current', (plant,), 1.)

    def test_batched_joint_search_matches_scalar_costs_with_distinct_components(self):
        from unittest.mock import patch

        j = joint_filter
        spec = j.problem('current', (j.BASE, *j.envelope()[0][1:3], j.Plant(None, delay_s=157.5e-9)), .84)
        x = np.repeat(decomposition.winners()['current'][None], 2, axis=0)
        f, z, d = np.array([j.F0, 31e3]), np.array([j.Z0, 3.]), [150e-9, 75e-9]
        with patch.object(type(spec.space), 'screen_batch', autospec=True, side_effect=type(spec.space).screen_batch) as scan:
            batch = j.population(spec, x, f, z, j.SCREEN, d)
        self.assertEqual(scan.call_count, len(spec.plants))
        for i, row in enumerate(batch):
            scalar = j.evaluate(spec, x[i], f[i], z[i], j.SCREEN, d[i])
            self.assertEqual(row['feasible'], scalar['feasible'])
            for key in ('cost', 'estimate_db', 'gain_db'):
                np.testing.assert_allclose(row[key], scalar[key], atol=1e-8)

    def test_stage1_archives_cover_the_full_search_and_pilot(self):
        from itertools import product

        def archive(name):
            return stage1.read(Path(stage1.__file__).parent/'data'/f'stage1{name}.csv')

        def key(row):
            return row['family'], int(row['order']), int(row['seed'])

        searches, checked = archive(''), archive('-validation')
        self.assertEqual(len(searches), 216)
        self.assertEqual(set(map(key, searches)), set(product(stage1.FAMILIES, stage1.ORDERS, stage1.SEEDS)))
        self.assertEqual([key(r) for r in searches if int(r['feasible_rows'])], list(map(key, checked)))
        picks = physical.shortlist(checked)
        pilot = archive('-physical')
        self.assertEqual(len(pilot), len(picks)*len(physical.CASES)*4)
        self.assertEqual(set(map(key, pilot)), set(map(key, picks)))
        finer = archive('-physical-confirm')
        grid = [r for r in finer if 'MHz' in r['case']]
        self.assertEqual(len(grid), 3*3*3*4)
        self.assertEqual({key(r) for r in grid}, {('independent', 7, s) for s in stage1.SEEDS})
        self.assertTrue(all(not r['error'] for r in pilot+finer))

    def test_physical_losses_match_complex_voltage_divider(self):
        hz = np.array([20., 1e3, 1e5, 500e3, 5e6])
        s = 2j*np.pi*hz
        model = stage1.model(5, 'independent')
        for load in (4., 8., None):
            plant = joint_filter.Plant(load)
            original = model.amplifier(model.sobol(1, 1490)[0], plant)
            y = 0. if load is None else 1/load
            zl = s*plant.inductance_h
            zc = 1/(s*plant.capacitance_f)
            for dcr, esr, pole in physical.CASES.values():
                perturbed = physical.perturb(original, plant, dcr, esr, pole)
                ratio = (1+zl*(y+1/zc))/(1+(zl+dcr)*(y+1/(zc+esr)))
                if pole:
                    ratio /= 1+s/(2*np.pi*pole)
                np.testing.assert_allclose(perturbed.loop.response(hz), original.loop.response(hz)*ratio, rtol=1e-7)
                m, = perturbed._systems
                v = [m.measurement[:-2] @ np.linalg.solve(w*np.eye(len(m.a))-m.a, m.b) for w in s]
                np.testing.assert_allclose(v, 1/(1+(zl+dcr)*(y+1/(zc+esr))), rtol=1e-8)

    def test_physical_shortlist_prefers_repeatability_and_keeps_low_order(self):
        rows = [{'order': order, 'seed': seed, 'family': 'current', 'passed': 'True',
                 'rated_thd_db': score, 'rated_imd_db': score-5}
                for order, count, score in [(5, 2, -95), (7, 3, -105), (9, 2, -110), (11, 1, -120)]
                for seed in range(count)]
        self.assertEqual([r['order'] for r in physical.shortlist(rows)], [5, 5, 7, 7, 7])

    def test_stage1_controls_order_input_and_corners(self):
        from unittest.mock import patch

        for order in stage1.ORDERS:
            for family in stage1.FAMILIES:
                model = stage1.model(order, family)
                self.assertEqual(model.order, order)
                if family == 'constrained':
                    self.assertEqual(model.reference, 'error')
                    continue
                self.assertEqual(model.paths[0].reference, 'error')
                self.assertEqual(bool(model.links), family == 'coupled')
                self.assertEqual(len(model.paths), 2 if family in ('current', 'hybrid') else 1)
                origin = any(p.frequency == 0 for p in model.paths[0].poles)
                self.assertEqual(origin, family in ('ideal', 'hybrid'))
        with patch.object(joint_filter, 'search') as search:
            stage1.optimize(7, 'hybrid', 1490)
            params = search.call_args.kwargs
            self.assertEqual(params['measurements'].thd, ((1e3, .5), (1e3, .84), (6e3, .5), (6e3, .84)))
            self.assertEqual(params['measurements'].imd_levels, (.2, .42))
            self.assertEqual(params['min_delay_ns'], 50.)
            self.assertEqual([p.load_ohm for p in params['extra_plants']], [None, 4.])
        groups = stage1_validation.panel()
        self.assertEqual([len(g) for g in groups], [11, 24, 9])
        self.assertEqual(len(set().union(*groups)), 44)

    def test_stage1_validation_never_drops_failed_searches_or_switching_windows(self):
        failed = {'cost': '1001', 'feasible': 'False'}
        history = [failed] * 1536
        self.assertEqual(stage1.summarize(history, 4)['feasible_rows'], 0)
        history[-1] = {'cost': '1.', 'feasible': 'True'}
        row = stage1.summarize(history, 4)
        self.assertEqual((row['cost_1152'], row['cost_1536']), (1001., 1.))
        cases = [{'group': group, 'screen': group != 'stress', 'error': '', 'switching': i < 2 and group != 'stress',
                  'standard_thd_db': -110., 'standard_imd_db': -115., 'rated_thd_db': -99.,
                  'rated_imd_db': -105., 'peak_db': -98.}
                 for group, count in [('train', 11), ('driver', 24), ('stress', 9)] for i in range(count)]
        self.assertTrue(stage1_validation.report(row, cases)['passed'])
        cases[0]['peak_db'] = np.nan
        self.assertFalse(stage1_validation.report(row, cases)['passed'])
        cases[0]['peak_db'] = -98.
        cases[12]['screen'] = False
        self.assertFalse(stage1_validation.report(row, cases)['passed'])

    def test_global_depth_uses_matched_full_domain_starts(self):
        from unittest.mock import patch

        from scipy.stats import qmc

        g = global_depth
        seed = g.SEEDS[0]
        n = decomposition.architecture('current').dimension
        draws = qmc.Sobol(n+2, seed=seed).random_base2(5)
        with (patch.object(g, 'GENERATIONS', 1),
              patch.object(joint_filter, 'population', return_value=[{'cost': 0} for _ in draws]) as ev):
            for arm, (thd, imd) in g.LEVELS.items():
                ev.reset_mock()
                g.optimize('current', seed, arm)
                spec = ev.call_args.args[0]
                self.assertEqual(spec.measurements.thd, ((1000, thd/100), (6000, thd/100)))
                self.assertEqual(spec.measurements.imd_levels, (imd/200,))
                np.testing.assert_allclose(spec.requirements.stability_duty_range, [.08, .92])
                ev.assert_called_once()
                np.testing.assert_allclose(ev.call_args.args[1], draws[:, :n])
                lo, hi = np.log(g.FILTER).T
                np.testing.assert_allclose(np.log(np.array(ev.call_args.args[2:4]).T), lo+draws[:, n:]*(hi-lo))

    def test_delay_floor_preserves_matched_starts_and_relative_tolerances(self):
        from unittest.mock import patch

        g, j = global_depth, joint_filter
        with (patch.object(g, 'GENERATIONS', 1),
              patch.object(j, 'population', side_effect=lambda *args: [{'cost': 0} for _ in args[1]]) as ev):
            g.optimize('current', g.SEEDS[0], 'A')
            fixed = ev.call_args.args
            ev.reset_mock()
            rows = g.optimize('current', g.SEEDS[0], 'A', min_delay_ns=50)
            self.assertEqual(len(rows), 32)
            call = ev.call_args.args
            for k in (1, 2, 3):
                np.testing.assert_array_equal(fixed[k], call[k])
            np.testing.assert_array_equal([row['delay_s'] for row in rows], call[5])
            self.assertTrue(np.all(call[5] >= 50e-9))
            with self.assertRaises(ValueError):
                g.optimize('current', g.SEEDS[0], 'A', min_delay_ns=0)
        spec = fixed[0]
        adjusted = [j.retune(p, 15e-6, 2e-6, 100e-9) for p in spec.plants]
        np.testing.assert_allclose([p.delay_s*1e9 for p in adjusted], [100, 100, 100, 95, 100, 100, 100, 105, 100, 105])
        self.assertIsNone(adjusted[-1].load_ohm)

    def test_delay_is_part_of_switching_replay_identity(self):
        import builtins
        from unittest.mock import patch

        from experiments.delay_floor import controls

        fixed = list(controls())
        self.assertEqual(len(fixed), 6)
        rows = [fixed[0], dict(fixed[0], delay_s=75e-9), fixed[0]]
        with patch.object(single_depth, 'verify', side_effect=lambda task: task[0]['delay_s']) as verify:
            checks = list(single_depth.validate(builtins, rows, [joint_filter.BASE]))
        self.assertEqual(verify.call_count, 2)
        self.assertEqual([v for _, v in checks], [[150e-9], [75e-9], [150e-9]])

    def test_max_delay_adds_only_an_unloaded_stability_corner(self):
        from dataclasses import replace
        from unittest.mock import patch

        g = global_depth
        with (patch.object(g, 'BUDGETS', (32,)),
              patch.object(joint_filter, 'population', return_value=[{'cost': 0} for _ in range(32)]) as ev):
            g.optimize('broad', g.SEEDS[0], 'E', extended=True, max_delay=False)
            baseline = ev.call_args.args[0]
            g.optimize('broad', g.SEEDS[0], 'E', extended=True)
            guarded = ev.call_args.args[0]
        self.assertEqual(guarded.plants, baseline.plants + (replace(baseline.plants[-1], delay_s=157.5e-9),))
        self.assertIsNone(guarded.plants[-1].load_ohm)
        self.assertEqual(guarded.measurements, baseline.measurements)
        self.assertEqual(guarded.requirements, baseline.requirements)

    def test_global_checkpoints_only_consider_feasible_points_already_seen(self):
        rows = [{'feasible': False, 'cost': -10}, {'feasible': True, 'cost': 2},
                {'feasible': True, 'cost': 2}, {'feasible': True, 'cost': -5}]
        self.assertIsNone(global_depth.checkpoint(rows, 1))
        self.assertIs(global_depth.checkpoint(rows, 3), rows[1])
        self.assertIs(global_depth.checkpoint(rows, 4), rows[3])

    def test_single_depth_changes_only_thd_and_counts_all_peak_misses(self):
        from dataclasses import replace

        s = single_depth
        self.assertEqual(s.measurements('control'), s.DEFAULT_TESTS)
        for arm in s.ARMS[1:]:
            tests = s.measurements(arm)
            self.assertEqual(replace(tests, thd=s.DEFAULT_TESTS.thd), s.DEFAULT_TESTS)
            self.assertEqual(tests.thd, ((1000, int(arm)/100), (6000, int(arm)/100)))
        check = {'screen': True, 'distortion_db': -1.}
        for label in ('1000_at_0.84', '2000', '3000', '6000_at_0.84', '7000'):
            check[f'track_{label}'] = True
            check[f'peak_thd_{label}_db'] = -95.
        self.assertEqual(s.summarize({}, [check])['worst_peak_db'], -95.)
        failed = dict(check, track_7000=False, peak_thd_7000_db=np.nan)
        report = s.summarize({}, [check, failed])
        self.assertEqual(report['misses'], 1)
        self.assertTrue(np.isnan(report['worst_peak_db']))

    def test_imd_search_varies_combined_depth_and_keeps_thd_at_half_scale(self):
        from dataclasses import replace

        s = single_depth
        control = s.measurements('control', imd=True)
        self.assertEqual(control, s.measurements('50'))
        self.assertEqual(control.imd_levels, (.15, .20))
        for arm in s.IMD_ARMS[1:]:
            tests = s.measurements(arm, imd=True)
            self.assertEqual(tests.imd_levels, (int(arm)/200,))
            self.assertEqual(replace(tests, imd_levels=control.imd_levels), control)
        with (speakers.DATA/'single-depth.csv').open() as file:
            row = next(csv.DictReader(file))
        for key in ('f0_hz', 'z0_ohm', 'l_h', 'c_f'):
            row[key] = float(row[key])
        plant = list(speakers.holdout((4.,), seed=1474))[12]
        result = s.verify((row, 12, plant, s.PEAK, ()), imd_probes=s.IMD_PROBES)
        self.assertEqual(result['error'], '')
        self.assertAlmostEqual(result['imd_60_db'], -121.066, delta=.01)
        self.assertAlmostEqual(result['imd_84_db'], -119.600, delta=.01)
        self.assertEqual(result['distortion_db'], control.distortion(
            result['standard_thd_db'], result['standard_imd_db']))

    def test_depth_profile_changes_thd_objective_without_moving_imd_targets(self):
        from dataclasses import replace

        j = joint_filter
        tests = j.profile_tests(.84)
        self.assertEqual(replace(tests, thd=j.DEFAULT_TESTS.thd), j.DEFAULT_TESTS)
        self.assertEqual(len(tests.thd), 8)
        for hz in j.PROFILE_HZ:
            np.testing.assert_allclose([m for f, m in tests.thd if hz == f], [.25, .5, .67, .84])
        np.testing.assert_allclose(j.depths(.9), [.25, .5, .7, .9])
        with self.assertRaises(ValueError):
            j.depths(.5)
        spec = j.problem('broad', (j.BASE,), .84)
        x = decomposition.winners()['broad'][None]
        default = spec.evaluate(x, options=j.SCREEN)
        profile = replace(spec, measurements=tests).evaluate(x, options=j.SCREEN)
        self.assertGreater(profile.objectives['distortion_db'].item(), default.objectives['distortion_db'].item())
        np.testing.assert_allclose(profile.diagnostics['imd_db'], default.diagnostics['imd_db'])

    def test_joint_filter_uses_one_window_for_tracking_and_terminal_thd(self):
        from unittest.mock import Mock

        j = joint_filter
        with (speakers.DATA/'joint-filter.csv').open() as file:
            row = next(r for r in csv.DictReader(file) if r['arm'] == 'joint' and r['family'] == 'broad')
        p = j.retune(next(speakers.holdout((4.,), seed=j.TEST)), float(row['l_h']), float(row['c_f']))
        amp = j.Input('broad', (1., 0.)).pair(np.array(json.loads(row['coordinates'])), p, capacitor=True)[0]
        bench = Mock(wraps=amp.at_idle(target_frequency_hz=500e3, options=j.OPTIONS))
        ok, thd = j.sustained(bench, 2000, .84)
        bench.distortion.assert_called_once_with(2000, .84, harmonics=11, ramp_s=.005, settle_s=.005, cycles=20)
        self.assertTrue(ok)
        self.assertAlmostEqual(thd, -90.91, delta=.05)
        bench.distortion.return_value = Mock(amplitudes=[.84], switching_frequency_hz=300e3, max_switching_gap_s=9e-6)
        ok, thd = j.sustained(bench, 2000, .84)
        self.assertFalse(ok)
        self.assertTrue(np.isnan(thd))

    def test_joint_filter_wider_duty_screen_catches_high_level_failure(self):
        plant = dict(cascade_search.panel(deviation.CONFIRM))[4]
        point = decomposition.winners()['current'][None]
        old, wide = [joint_filter.problem('current', (plant,), m).evaluate(point, options=joint_filter.OPTIONS)
                     for m in (.80, .84)]
        self.assertTrue(old.feasible.item())
        self.assertTrue(wide.constraints['unstable'].item())
        self.assertGreater(wide.diagnostics['normal_max_radius'].item(), 1.)

    def test_long_hold_only_for_large_reversals(self):
        for sign in (-1., 1.):
            self.assertEqual(settling.reversal_hold(2*sign, -.5*sign), 'fixed200')
            self.assertEqual(settling.reversal_hold(2*sign, -.49*sign), 'fixed20')
            self.assertEqual(settling.reversal_hold(2*sign, .75*sign), 'fixed20')

    def test_cycle_average_and_last_exit_settling(self):
        plant = next(speakers.holdout((4., 8.), seed=settling.SEED))
        x = decomposition.winners()['current']
        amp = input_synthesis.Input('current', (1., 0.)).amplifier(x, plant)
        target = max(amp.solve(.4, options=decomposition.OPTIONS).points, key=lambda p: p.frequency_hz)
        trace = amp.transient(.003, initial=target)
        times, mean = settling.cycle_voltage(plant, target.state, trace.switching_times_s-.001, trace.final_state)
        self.assertGreater(len(mean), 500)
        np.testing.assert_allclose(mean, 2*target.duty-1, atol=1e-8, rtol=0)
        error = np.zeros_like(mean)
        error[-5] = .003
        self.assertEqual(settling.settled(times, error, .001), times[-5]*1e6)
        error[-4] = .003
        self.assertTrue(np.isnan(settling.settled(times, error, .001)))

    def test_handover_requires_four_completed_post_release_cycles(self):
        ready = decomposition.qualified_edges
        rises = np.arange(11)
        duty = np.full(10, .7)
        np.testing.assert_array_equal(ready(rises, duty, 2, .4), [6, 7, 8, 9, 10])
        duty[5] = .72  # Close to command, but too large a change between cycles.
        np.testing.assert_array_equal(ready(rises, duty, 2, .4), [10])
        self.assertFalse(ready(rises, duty, 2, .7).size)
        self.assertFalse(ready(rises[:4], duty[:3], 0, .4).size)

    def test_small_step_separates_carrier_capture_from_driver_settling(self):
        plant = next(speakers.holdout((4., 8.), seed=1441))
        x = decomposition.winners()['current']
        amp = input_synthesis.Input('current', (1., 0.)).amplifier(x, plant)
        idle, target = [max(amp.solve(v, options=decomposition.OPTIONS).points, key=lambda p: p.frequency_hz)
                        for v in (0., .01)]
        row = handover.measure(amp, target, plant, (idle.state, 0., []))
        self.assertTrue(row['carrier'] and row['load_miss'])
        self.assertFalse(row['confirmed'])
        self.assertLess(row['voltage_error'], 1e-5)
        self.assertGreater(handover.clamped_error(plant), 1e-4)

    def test_distributed_reference_taps_never_drive_plant_or_removed_states_in_bypass(self):
        plant = exchange_validation.panel()[1]
        x = decomposition.winners()['current']
        error = input_synthesis.Input('current', (1., 0.))
        taps = np.arange(1., error.order-1)
        mixed = input_synthesis.Input('current', np.r_[1., 0., 0., taps])
        for a, b in zip(error.pair(x, plant)[:2], mixed.pair(x, plant)[:2], strict=True):
            u, v = a._systems[0], b._systems[0]
            for key in ('a', 'b', 'c', 'd', 'input_d'):
                np.testing.assert_array_equal(getattr(u, key), getattr(v, key))
            n = len(plant.matrices(1, 2)[1][0])
            expected = np.r_[np.zeros(n), taps[:len(u.b)-n]]
            np.testing.assert_allclose((v.input_b-u.input_b)*u.scale, 2*np.pi*1e3*expected)

    def test_distributed_fit_penalizes_fragile_cancellation(self):
        family = 'broad'
        x = decomposition.winners()[family]
        plant = next(speakers.holdout((4., 8.), seed=1440))
        routes = distributed_input.routes(family, x)
        rows = distributed_input.response((family, x, routes, 0, plant))
        by_route = {r['route']: r for r in rows}
        self.assertEqual(by_route['single']['extras'], 1)
        self.assertLess(by_route['robust']['corner_db'], by_route['all']['corner_db'])
        self.assertLess(by_route['all']['peak_db'], by_route['error']['peak_db'])
        self.assertLess(by_route['all']['bypass_dc'], 0.)
        self.assertEqual(by_route['correction']['bypass_dc'], by_route['error']['bypass_dc'])

    def test_reference_fit_preserves_feedback_and_superposes_at_the_capacitor(self):
        plant = exchange_validation.panel()[1]
        hz = np.array([0., 20., 1e3, 20e3])
        for family, x in decomposition.winners().items():
            weights = input_synthesis.fit(family, x)
            error, direct, fitted = [input_synthesis.Input(family, w) for w in ((1., 0.), (0., 1.), weights)]
            outputs = [input_synthesis.output(m, x, plant, hz) for m in (error, direct, fitted)]
            np.testing.assert_allclose(outputs[2], weights[0]*outputs[0] + weights[1]*outputs[1], atol=1e-10)
            self.assertLess(np.max(abs(outputs[2]-1)), .001)
            amps = [m.amplifier(x, plant) for m in (direct, fitted)]
            np.testing.assert_allclose(amps[0].loop.response(hz[1:]), amps[1].loop.response(hz[1:]))

    def test_fixed_source_cannot_hide_bad_direct_injection(self):
        x = decomposition.winners()['broad']
        plant = exchange_validation.panel()[0]
        for name, w, expected in [('direct', (0., 1.), False), ('error', (1., 0.), True)]:
            row = input_synthesis.fixed(('broad', x, name, w, 0, plant))
            self.assertEqual(row['tracking'], expected)
            if expected:
                self.assertFalse(row['failure'])
                self.assertLess(row['level_error'], .001)

    def test_deviation_replay_matches_sensed_voltage_and_continuous_rc(self):
        d = deviation
        family = 'current'
        x = decomposition.winners()[family]
        zero = moving_recovery.frozen()[family][0]
        plant = next(speakers.holdout((4.,), seed=d.SCREEN))
        pair = d.cascade(family, x, zero, plant)
        model = d.fit(d.cascade(family, x, zero, d.Plant(4.))[1])
        gain, tau = model
        times = np.array([0., tau, 2*tau])
        np.testing.assert_allclose(d.expected(model, 0., (1., 0.), 0, times), gain*(1-np.exp(-times/tau)))
        idle = max(pair[0].solve(0., options=d.OPTIONS).points, key=lambda p: p.frequency_hz)
        state = d.generator(idle.state, .6, .3)
        hz = 10000
        for path in d.paths(pair, hz, plant.delay_s, isolated=0.):
            run = d.simulate(path, state, 25e-6)
            wave = run.sample(d.RATE)
            expected = d.expected(model, 0., state.x[-2:], hz, wave.time_s)
            error = d.deviation(d.observer(plant), run, hz, model, 0., wave.time_s)
            np.testing.assert_allclose(error, abs(expected-wave.output), atol=1e-9)
            # Changing segments must not reset the predictor.
            at = d.expected(model, 0., state.x[-2:], hz, run.duration_s)
            future = d.expected(model, at, run.final_state.x[-2:], hz, times)
            np.testing.assert_allclose(future, d.expected(model, 0., state.x[-2:], hz, times+run.duration_s))

    def test_deviation_detector_is_causal_with_error_dependent_release(self):
        hit, peak = deviation.detect([0., .25, .26, 2.], 0., .25, False)
        self.assertEqual((hit, peak), (2, .26))
        decay = np.zeros(100)
        small, _ = deviation.detect(decay, peak, .06, True)
        large, _ = deviation.detect(decay, 2., .06, True)
        self.assertLess(small, large)
        self.assertIsNone(deviation.detect(np.full(100, .07), peak, .06, True)[0])

    def test_deviation_reset_restores_without_a_scheduled_hold(self):
        family = 'current'
        x = decomposition.winners()[family]
        zero = moving_recovery.frozen()[family][0]
        model = deviation.fit(deviation.cascade(family, x, zero, deviation.Plant(4.))[1])
        i, plant = cascade_search.panel(deviation.CONFIRM)[0]
        rows = deviation.probe((family, x, zero, model, i, plant, deviation.CONFIRM, [((.25, .06), 'reset', 30)]))
        scores = {r['detector']: r for r in deviation.summarize(rows)}
        self.assertEqual(scores['model']['cases'], 12)
        self.assertGreater(scores['model']['overload_ok'], scores['full']['overload_ok'])
        self.assertLess(scores['model']['step_entry_us'], 1.)
        self.assertLess(scores['model']['step_exit_us'], scores['watchdog']['step_exit_us'])

    def test_bridge_watchdog_and_continuous_tone_on_a_driver(self):
        m = moving_recovery
        plant = next(speakers.holdout((4.,), seed=m.SCREEN))
        x = decomposition.winners()['current']
        model = input_synthesis.Input('current', (1., 0.)).model
        pair = decomposition.circuits(plant, model, x, decomposition.FINAL['current'], recovery_khz=m.COMMON)
        idle = max(pair[0].solve(0., options=decomposition.OPTIONS).points, key=lambda p: p.frequency_hz)
        pre = m.simulate(pair[0], idle, 10e-6)
        bridge = [pre.switching_times_s[-1]-pre.duration_s]
        clip = m.paths(pair, 0, plant.delay_s)
        hz = 10000
        tone = m.paths(pair, hz, plant.delay_s)
        events, run, age, _ = m.protect(clip, tone, pre.final_state, (2., .0005, .6, 0.), hold=200e-6, bridge=bridge)
        self.assertEqual(len(events), 2)
        self.assertAlmostEqual(events[0]-max(t for t in bridge if t < events[0]), m.GAP, places=12)
        self.assertGreater(events[1], .0007)
        a, b = plant.matrices(1, 2)
        error, rate, gap = m.measure((a[0], b[0]), hz, run, age, n=len(b[0]))
        self.assertTrue(error < .05 and rate > 200e3 and gap < m.GAP)
        wave = run.sample(5e6)
        sine, cosine = run.initial_state.x[-2:]
        ratio = 2*np.mean(wave.output*np.exp(-2j*np.pi*hz*wave.time_s))/(sine-1j*cosine)
        self.assertAlmostEqual(error, abs(ratio-1), delta=2e-5)

    def test_cascade_restoration_preserves_nominal_and_intermediate_responses(self):
        plant = next(speakers.holdout((4.,), seed=cascade_search.TRAIN))
        x = decomposition.winners()['broad']
        model = input_synthesis.Input('broad', (1., 0.)).model
        split = decomposition.FINAL['broad']
        full, inner, _ = decomposition.circuits(plant, model, x, split)
        pair = decomposition.circuits(plant, model, x, split, middle=(1, 1), recovery_khz=(400, 30))
        normal, tuned, off, stage = pair
        self.assertEqual(off.shape, (3, 3))
        hz = np.geomspace(20., 4e6, 128)
        np.testing.assert_allclose(normal.loop.response(hz), full.loop.response(hz), rtol=1e-6)
        _, expected, _ = decomposition.circuits(plant, model, x, ('cascade', 5, 3, 'off'))
        np.testing.assert_allclose(stage.loop.response(hz), expected.loop.response(hz), rtol=1e-6)
        p, z, _ = decomposition.factors(model, x)[0]
        original = (1-2j*np.pi*hz/z[2])/(1-2j*np.pi*hz/p[-1])
        lead = (1+1j*hz/30e3)/(1+1j*hz/400e3)
        np.testing.assert_allclose(tuned.loop.response(hz), inner.loop.response(hz)*lead/original, rtol=1e-6)
        idle = max(normal.solve(0., options=decomposition.OPTIONS).points, key=lambda p: p.frequency_hz)
        state, hold, prior = cascade_search.restore(pair, idle, 0., 50, 2.)
        self.assertGreaterEqual(hold, 50e-6)
        trace = normal.transient(.002-hold, initial=state, input_voltage=0.)
        # Independent replay catches lost plant state or missing edges at either switch.
        edges = np.r_[prior, trace.switching_times_s+hold]
        settling.cycle_voltage(plant, idle.state, edges, trace.final_state)

    def test_feedback_splits_preserve_nominal_response_and_conjugate_pairs(self):
        plant = exchange_validation.panel()[1]
        count = 0
        for family, x in decomposition.winners().items():
            model = space(8 if family == 'current' else 6, family)
            paths = decomposition.factors(model, x)
            splits = list(decomposition.splits(paths))
            self.assertIn(decomposition.FINAL[family], splits)
            for split in splits:
                # circuits also checks feedback and reference against the original model.
                full, inner, disconnected = decomposition.circuits(plant, model, x, split)
                self.assertGreater(len(disconnected), 0)
                self.assertEqual(len(full._systems[0].a), len(inner._systems[0].a) + len(disconnected))
            count += len(splits)
        self.assertEqual(count, 91)

    def test_reduced_current_loop_needs_correction_discharge(self):
        x = decomposition.winners()['current']
        split = decomposition.FINAL['current']
        trials = [(20, policy, 2., 50) for policy in ('sync', 'sync_bleed')]
        natural, discharged = decomposition.evaluate(('current', x, split, 0, exchange_validation.panel()[0], trials))
        self.assertEqual(natural['modes'], 1)
        self.assertEqual(natural['removed'], 4)
        self.assertFalse(natural['carrier'])
        self.assertTrue(discharged['carrier'])
        self.assertGreaterEqual(discharged['actual_us'], 20.2)

    def test_exchange_challenges_stay_in_the_speaker_envelope(self):
        driver = exchange.load(8., [27e-6, 714e-9, 150e-9, .2e-3, 50., 2., .8, 4., 10.])
        self.assertEqual(driver.speaker.coil_h, .4e-3)
        self.assertEqual(driver.speaker.loss_ohm, 80.)
        shunt = exchange.load(4., [33e-6, 646e-9, 150e-9, 1000.])
        self.assertEqual(shunt.parallel_rc[0], 12.)
        self.assertAlmostEqual(1/(2*np.pi*np.prod(shunt.parallel_rc)), 1000.)
        plants = exchange_validation.panel()
        self.assertEqual(len(set(plants)), 205)
        self.assertTrue(set(plants[109:]).isdisjoint(plants[:109]))
        self.assertEqual(sum(p.load_ohm is None for p in plants), 1)

    def test_overload_release_preserves_the_plant(self):
        from socd.sim import TransientState

        plant = global_pilot.envelope()[0][1]
        # Two LC states, six controller states and three driver states.
        x = np.arange(11, dtype=float)
        state = TransientState(x, -1, 1., np.array([50e-9]), 2.)
        restart = clip_release.release(plant, 8, state, 0., brake=True)
        np.testing.assert_array_equal(restart.x, [0., 1., 0., 0., 0., 0., 0., 0., 8., 9., 10.])
        np.testing.assert_array_equal(state.x, np.arange(11))
        self.assertEqual(restart.pending_s.size, 0)
        self.assertEqual(restart.input_voltage, 0.)

    def test_exchange_archive_requires_switching_on_every_loaded_plant(self):
        with (speakers.DATA/'exchange.csv').open() as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), len(exchange.PARENTS)*len(exchange.ARMS))
        for r in rows:
            failed = any(int(r[k+'_failures']) for k in ('pilot', 'random', 'corners'))
            self.assertEqual(bool(r['worst_db']), not failed)
            if not failed:
                self.assertEqual(int(r['tracking']), 204)
        adaptive = [r for r in rows if r['arm'] == 'exchange']
        self.assertEqual(len(adaptive), 6)
        self.assertEqual(sum(float(r['worst_db']) <= 0 for r in adaptive), 3)
        self.assertTrue(all(int(r['both_clips']) == 0 for r in adaptive))

    def test_fallback_carrier_capture_is_not_full_recovery(self):
        with (speakers.DATA/'clip-release.csv').open() as file:
            rows = list(csv.DictReader(file))
        plants = exchange_validation.panel()
        expected = {(i, sign) for i, p in enumerate(plants) if p.load_ohm is not None for sign in (-2., 2.)}
        self.assertEqual(len(rows), len(expected))
        self.assertEqual({(int(r['plant']), float(r['level'])) for r in rows}, expected)
        self.assertTrue(all(r['carrier_2ms'] == 'True' and r['end'] == 'TARGET' for r in rows))
        early = [r for r in rows if float(r['confirmed_s']) <= .002]
        self.assertEqual(len(early), 126)
        self.assertFalse(any(plants[int(r['plant'])].speaker for r in early))

    def test_local_refinement_keeps_a_fresh_load_panel_and_separate_clip_results(self):
        with (speakers.DATA/'local-refinement.csv').open() as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len({(r['train'], r['parent'], r['method']) for r in rows}), 60)
        for train, failed, hits in [('9', 14, 2), ('12', 1, 12)]:
            picks = [r for r in rows if r['train'] == train]
            self.assertEqual(sum(int(r['evaluations']) for r in picks), 30*128)
            self.assertEqual(sum(int(r['seed1428_failures']) > 0 for r in picks), failed)
            full = [r for r in picks if int(r['full_checks']) == 140]
            self.assertEqual(len(full), hits)
            for r in full:
                self.assertLessEqual(float(r['worst_thd_db']), -110)
                self.assertLessEqual(float(r['worst_imd_db']), -115)
                self.assertEqual(r['clip_recoveries'], '0')
                self.assertLess(float(r['competing_hz']), 60e3)

    def test_wide_idle_scan_is_not_a_recovery_gate(self):
        with (speakers.DATA/'pilot-modes.csv').open() as file:
            rows = [r for r in csv.DictReader(file) if r['tracking'] == 'ok']
        self.assertEqual(len(rows), 161)
        self.assertTrue(all((int(r['coarse']) > 0) == (int(r['wide']) > 0) for r in rows))
        flagged = [r for r in rows if int(r['wide']) > 0]
        self.assertEqual(sum(r['clips'] == '0' for r in flagged), 129)
        self.assertEqual(sum(r['clips'] == '2' for r in flagged), 2)

    def test_global_pilot_keeps_two_ohms_out_of_qualification(self):
        with (speakers.DATA/'global-pilot.csv').open() as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len({r['design'] for r in rows}), 170)
        qualified = [r for r in rows if r['qualified'] == 'True']
        self.assertEqual(qualified, [r for r in rows if r['train_failures'] == r['unseen_failures'] == '0'])
        self.assertEqual(len(qualified), 111)
        winners = [r for r in qualified if float(r['excess_db']) <= 0]
        self.assertEqual(len(winners), 2)
        self.assertTrue(all(int(r['stress_failures']) > 0 for r in winners))

    def test_rating_search_is_paired(self):
        train, probes, grid = impedance.conditions()
        self.assertEqual(len(grid), len(set(grid)))
        self.assertTrue(set(train).isdisjoint(probes))
        self.assertTrue(set(train + probes) <= set(grid))
        for n, rating in enumerate(impedance.RATINGS, 1):
            block = impedance.subset(grid, n)[-38:]
            self.assertEqual(tuple(impedance.scaled(p, 4.) for p in block), grid[:38])
            self.assertEqual({p.load_ohm for p in block}, {rating})
            blind = tuple(speakers.holdout((rating,), seed=1425))
            self.assertEqual(block[-16:], blind)
            self.assertTrue(set(blind).isdisjoint(train + probes))

    def test_rating_search_cross_checks_every_finalist(self):
        with (speakers.DATA/'impedance-shortlist.csv').open() as f:
            rows = list(csv.DictReader(f))
        with gzip.open(speakers.DATA/'impedance-checks.csv.gz', 'rt') as f:
            checks = list(csv.DictReader(f))
        self.assertEqual(len(rows), 40)
        self.assertEqual(len(checks), 40*115)
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            list(impedance.results(rows, checks[:-1]))
        table = list(impedance.results(rows, checks))
        counts = [[sum(r['arm'] == a and r['tested'] == b and not r['failed'] for r in table)
                   for b in impedance.ARMS] for a in impedance.ARMS]
        self.assertEqual(counts, [[14, 14, 0], [12, 12, 1], [13, 13, 9]])
        for arm, expected in zip(impedance.ARMS, (-129.15, -126.31, -115.44), strict=True):
            best = min(r['thd_db'] for r in table if r['arm'] == arm == r['tested'] and not r['failed'])
            self.assertAlmostEqual(best, expected, delta=.01)
        for r in rows:
            group = [s for s in table if r['arm'] == s['arm'] and robustness.identity(r) == robustness.identity(s)]
            self.assertEqual([s['tested'] for s in group], list(impedance.ARMS))
            for a, b in pairwise(group):
                if not b['failed']:
                    self.assertFalse(a['failed'])
                    self.assertLessEqual(a['thd_db'], b['thd_db'])
                    self.assertLessEqual(a['imd_db'], b['imd_db'])
                    self.assertGreaterEqual(a['gain_db'], b['gain_db'])

    def test_speaker_search_keeps_a_blind_set(self):
        for ratings in ((6.,), (4., 8.), (2., 4., 8.)):
            train, extra = speakers.envelope(ratings)
            blind = tuple(speakers.holdout(ratings))
            self.assertEqual({p.load_ohm for p in train + extra + blind if p.speaker}, set(ratings))
            self.assertEqual(len(set(train + extra + blind)), len(train + extra + blind))
        grid = train + extra
        self.assertEqual((len(grid), len(blind)), (96, 48))
        with (speakers.DATA/'speaker-shortlist.csv').open() as f:
            designs = [r for r in csv.DictReader(f) if r['phase'] == 'refit']
        with gzip.open(speakers.DATA/'speaker-checks.csv.gz', 'rt') as f:
            checks = [r for r in csv.DictReader(f) if r['phase'] == 'refit']
        fit = [r for r in checks if int(r['plant']) < len(grid)]
        results = list(speakers.summarize(designs, fit, grid))
        self.assertEqual(len(results), 8)
        self.assertTrue(all(not r['failed'] for r in results))
        self.assertEqual(sum(r['thd_db'] <= -110 and r['imd_db'] <= -115 for r in results), 2)
        results = list(speakers.summarize(designs, checks, grid + blind))
        self.assertTrue(all(r['failed'] and np.isnan(r['thd_db']) for r in results))
        rejected = [r for r in checks if r['failed']]
        self.assertEqual(len(rejected), 28)
        for r in rejected:
            p = (grid + blind)[int(r['plant'])]
            self.assertTrue(p.load_ohm == 2 and p.parallel_rc)
            self.assertEqual(r['failed'], 'idle')
            self.assertGreater(float(r['idle_hz']), 600e3)
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            list(speakers.summarize(designs, checks[:-1], grid + blind))

    def test_range_comparison_separates_training_from_new_loads(self):
        for ratings in ((6.,), (4., 8.), (2., 4., 8.)):
            train, probes, grid, fresh = switching_range.conditions(ratings)
            self.assertEqual(len(grid), len(set(grid)))
            self.assertFalse(set(train) & set(probes))
            self.assertFalse(set(train + probes) & set(fresh))
        self.assertEqual((len(train), len(grid)), (25, 192))
        self.assertTrue(set(grid[108:112]) <= set(train))
        for limits in switching_range.BANDS.values():
            target = limits.target_frequency_hz or np.mean(limits.idle_frequency_range_hz)
            self.assertEqual(target, 500e3)

    def test_idle_limits_rescore_identical_switching_checks(self):
        with (speakers.DATA/'range-shortlist.csv').open() as f:
            rows = list(csv.DictReader(f))
        with gzip.open(speakers.DATA/'range-checks.csv.gz', 'rt') as f:
            checks = list(csv.DictReader(f))
        grid = switching_range.conditions((2., 4., 8.))[2]
        report = list(switching_range.results(rows, checks, grid))
        self.assertEqual(len(report), 30)
        self.assertEqual(sum(r['startup_timeouts'] for r in report), 89)
        for group, expected in [('frozen', (0, 8, 8, 2)), ('ceiling', (0, 10, 10, 1)), ('wide', (0, 0, 12, 4))]:
            picks = [r for r in report if r['phase'] == group]
            counts = [sum(r[f'passes_{band}'] for r in picks) for band in switching_range.BANDS]
            self.assertEqual((*counts, sum(r['meets_targets'] for r in picks)), expected)
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            list(switching_range.results(rows, checks[:-1], grid))

    def test_equal_order_and_frequency_mapping(self):
        for n in ORDERS:
            for family in FAMILIES:
                self.assertEqual(space(n, family).order, n)
            log, linear = space(n, 'independent'), space(n, 'linear')
            x = log.sobol(3, SEEDS[0])
            np.testing.assert_array_equal(x, linear.sobol(3, SEEDS[0]))
            log_values, lin_values = log.values(x), linear.values(x)
            for name, bounds, _ in log.parameters:
                if name.endswith('.hz'):
                    self.assertTrue((lin_values[name] > log_values[name]).all())
                else:
                    np.testing.assert_array_equal(lin_values[name], log_values[name])
            self.assertFalse(np.allclose(log.decode(x).poles, linear.decode(x).poles))

    def test_frontier_includes_the_lc_pair_at_every_order(self):
        for order in frontier.ORDERS:
            for family in frontier.FAMILIES:
                model = space(order, family)
                self.assertEqual(model.order, order)
                loop = model.decode(np.full((1, model.dimension), .5))
                self.assertEqual(loop.poles.shape, (1, order))

    def test_frontier_excludes_failed_rows_and_retains_empty_seeds(self):
        base = {'order': 5, 'seed': SEEDS[0], 'status': 'ok', 'clip_positive': 'timeout', 'clip_negative': 'timeout',
                'thd_db': -115., 'imd_db': -120., 'measured_db': -5., 'gain_db': 60.}
        trade = dict(base, thd_db=-114., measured_db=-4., gain_db=62.)
        rows = [base, trade, dict(base, gain_db=58.), dict(base, measured_db=-10., status='off_target')]
        self.assertEqual(frontier.front(rows), [base, trade])
        summary = frontier.summarize(rows)
        self.assertEqual(len(summary), len(frontier.ORDERS)*len(SEEDS))
        only, = [r for r in summary if r['verified_hv']]
        self.assertEqual((only['accepted'], only['best_excess_db'], only['gain_db']), (3, -5., 62.))
        self.assertEqual(only['recovered'], 0)

    def test_joint_search_reserves_forty_conditions_for_verification(self):
        training = set(robust_search.TRAIN)
        held_out = set(robust_search.HELD_OUT)
        self.assertEqual((len(training), len(held_out)), (5, 40))
        self.assertTrue(training.isdisjoint(held_out))
        self.assertEqual(training | held_out, {robustness.Plant()} | {p for _, ps in robustness.stages() for p in ps})
        with (frontier.DATA / 'robust-shortlist.csv').open() as file:
            rows = list(csv.DictReader(file))
        with gzip.open(frontier.DATA / 'robust-checks.csv.gz', 'rt') as file:
            checks = list(csv.DictReader(file))
        self.assertEqual(len(set(map(robustness.identity, rows))), len(rows))
        trained, final = robust_search.replay(rows, checks)
        self.assertEqual(len(trained), 31)
        self.assertEqual(len(final), 29)
        ref = robust_search.benchmark()
        ahead = [r for r in final if r['gain_db'] > ref['gain_db'] and r['thd_db'] < ref['thd_db']
                 and r['imd_db'] < ref['imd_db']]
        self.assertEqual(list(map(robustness.identity, ahead)), [('8', 'ideal', '945', '2')])
        self.assertEqual(sum(r['measured_db'] <= 0 for r in final), 10)
        self.assertTrue(all(r['order'] == '8' for r in frontier.front(final)))
        with self.assertRaisesRegex(ValueError, 'corners'):
            robust_search.replay(rows, checks[:-1])
        for row in final:
            group = [r for r in checks if robustness.identity(r) == robustness.identity(row)]
            self.assertEqual(len(group), 45)
            self.assertTrue(all(r['status'] == 'ok' for r in group))
            self.assertEqual(row['gain_db'], min(float(r['gain_db']) for r in group))
            self.assertEqual(row['thd_db'], max(float(r['thd_db']) for r in group))
            self.assertEqual(row['imd_db'], max(float(r['imd_db']) for r in group))

    def test_robustness_requires_every_corner(self):
        rows = robustness.candidates()
        self.assertEqual(len(rows), 255)
        with gzip.open(frontier.DATA / 'robustness.csv.gz', 'rt') as file:
            records = list(csv.DictReader(file))
        for (stage, plants), expected in zip(robustness.stages(), [37, 24, 9], strict=True):
            checks = [r for r in records if r['stage'] == stage]
            with self.assertRaisesRegex(ValueError, 'corners'):
                robustness.summarize(rows, checks[:-1] + checks[:1], plants)
            rows = robustness.summarize(rows, checks, plants)
            self.assertEqual(len(rows), expected)
        best, = [r for r in rows if robustness.beats_references(r)]
        self.assertEqual(robustness.identity(best), ('11', 'ideal', '941', '4'))
        self.assertAlmostEqual(best['measured_db'], -6.8292, places=3)
        self.assertAlmostEqual(best['gain_db'], 61.21, places=2)
        self.assertEqual((best['startup'], best['clip_positive'], best['clip_negative']),
                         ('recovered', 'failed', 'failed'))

    def test_uncertain_order_eight_corner_at_higher_resolution(self):
        from dataclasses import replace

        from socd.opt import Plant
        from socd.opt.verify import switching

        key = ('8', 'ideal', '945', '1')
        row = next(r for r in robustness.candidates() if robustness.identity(r) == key)
        point = json.loads(row['coordinates'])
        plant = Plant(8., 33e-6, 714e-9, 157.5e-9)
        model = space(8, 'ideal')
        options = replace(robustness.OPTIONS, harmonics=3000, frequency_points=1200, waveform_points=192)
        result = model.amplifier(point, plant).characterize(
            (.05, .95), include_duties=(.1, .9), target_frequency_hz=500e3, duty_points=91,
            max_evaluations=1500, options=options)
        self.assertTrue(result.converged and result.full_duty_coverage)
        normal = (result.sweep.duties >= .1) & (result.sweep.duties <= .9)
        self.assertLess(result.sweep.spectral_radius[normal].max(), .98)
        problem = robustness.study(8)
        check = switching(model, point, plant, problem.requirements, options, measurements=problem.measurements)
        self.assertEqual(check['status'], 'ok')
        self.assertAlmostEqual(check['thd_db'], -113.25, delta=.01)
        self.assertAlmostEqual(check['imd_db'], -118.05, delta=.01)

    def test_frontier_reuses_the_pilot(self):
        def scores(path):
            with gzip.open(frontier.DATA / path, 'rt') as file:
                return {(r['order'], r['family'], r['seed'], r['candidate']): (r['status'], r['measured_db'], r['coordinates'])
                        for r in csv.DictReader(file) if int(r['order']) in ORDERS and r['family'] in frontier.FAMILIES}

        original = scores('representation-finalists.csv.gz')
        self.assertTrue(original)
        self.assertEqual(scores('frontier.csv.gz'), original)

    def test_verified_fronts_from_saved_shortlists(self):
        data = Path(__file__).parents[1] / 'experiments' / 'data'
        groups = defaultdict(list)
        with gzip.open(data / 'representation-finalists.csv.gz', 'rt') as file:
            for row in csv.DictReader(file):
                groups[int(row['order']), row['family'], int(row['seed'])].append(row)
        with (data / 'representations.csv').open() as file:
            runs = list(csv.DictReader(file))
        self.assertEqual(len(runs), len(ORDERS)*len(FAMILIES)*len(SEEDS))
        for run in runs:
            n, family, seed = int(run['order']), run['family'], int(run['seed'])
            rows = groups.pop((n, family, seed), [])
            self.assertEqual(len(rows), int(run['rechecked']))
            self.assertEqual(sum(r['status'] == 'ok' for r in rows), int(run['on_target']))
            self.assertAlmostEqual(verified(n, rows)['verified_hv'], float(run['verified_hv']))
        self.assertFalse(groups)

    def test_broad_outlier_replays_at_longer_windows(self):
        data = Path(__file__).parents[1] / 'experiments' / 'data'
        with gzip.open(data / 'representation-finalists.csv.gz', 'rt') as file:
            row = min((r for r in csv.DictReader(file) if r['status'] == 'ok'), key=lambda r: float(r['measured_db']))
        amp = space(int(row['order']), row['family']).amplifier(json.loads(row['coordinates']))
        bench = amp.at_idle(target_frequency_hz=500e3)
        thd = bench.distortion(1e3, .5/abs(bench.response(1e3)), cycles=16, bandwidth_hz=22e3)
        tones = (19e3, 20e3)
        imd = bench.imd(tones, .2/abs(bench.response(tones)), cycles=16, bandwidth_hz=22e3)
        self.assertAlmostEqual(thd.thd_db, float(row['thd_db']), delta=.01)
        self.assertAlmostEqual(imd.imd_db, float(row['imd_db']), delta=.01)
