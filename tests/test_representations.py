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
        clip_release,
        decomposition,
        distributed_input,
        exchange,
        exchange_validation,
        frontier,
        global_pilot,
        impedance,
        input_synthesis,
        pilot_fidelity,
        robust_search,
        robustness,
        speakers,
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
