import os
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from socd.opt import Plant, Resources

if find_spec('pymoo'):
    from experiments.pilot_execution import (
        WIDE_GENERATIONS,
        WIDE_JOBS,
        WIDE_POPULATION,
        verify,
    )


def _pid(_):
    return os.getpid()


class ExecutionTests(unittest.TestCase):
    def test_bounded_stages_and_ordered_results(self):
        for args in ((0,), (2, -1), (1, 2), (True,)):
            with self.assertRaises(ValueError):
                Resources(*args)
        events = []

        def job(name):
            first = yield 'search', abs, [-5, -3]
            events.append((name, 'search'))
            empty = yield 'scan', str, []
            self.assertEqual(empty, [])
            measured = yield 'switching', str, first
            events.append((name, measured))

        stats = Resources(2).execute([job('a'), job('b')])
        self.assertEqual(stats['tasks'], {'search': 4, 'switching': 4})
        self.assertIn('search+switching', stats['wait_s'])
        for name in ('a', 'b'):
            self.assertIn((name, ['5', '3']), events)

    def test_switching_reuses_inflight_and_completed_work_only_when_requested(self):
        def job():
            batch = yield 'switching', abs, [-1, -1, -2]
            self.assertEqual(batch, [1, 1, 2])
            repeat = yield 'switching', abs, [-2]
            self.assertEqual(repeat, [2])

        stats = Resources(3).execute([job(), job()], switching_key=int)
        self.assertEqual(stats['tasks'], {'switching': 2})

    def test_cpu_analysis_uses_free_slots_and_runs_each_job_once(self):
        from numba import config, get_num_threads

        seen = []

        def scan(value):
            seen.append(value)
            return get_num_threads()

        def job():
            widths = yield 'search', scan, [1, 2]
            self.assertEqual(widths, [min(3, config.NUMBA_NUM_THREADS)]*2)

        Resources(3).execute([job()])
        self.assertEqual(seen, [1, 2])

    def test_spawned_analysis_shares_the_pool_across_stages(self):
        def job():
            search, = yield 'search', _pid, [None]
            scan, = yield 'scan', _pid, [None]
            self.assertNotEqual(search, os.getpid())
            self.assertEqual(search, scan)

        Resources(1).execute([job()], analysis_processes=True)

    def test_worker_error_stops_the_dependent_batch(self):
        def job():
            yield 'search', int, ['invalid']
            self.fail('continued after failed search')

        with self.assertRaises(ValueError):
            Resources(1).execute([job()])


@unittest.skipUnless(find_spec('pymoo'), 'requires the opt extra')
class PilotExecutionTests(unittest.TestCase):
    def test_wide_fixed_lc_budget(self):
        self.assertEqual(len(set(WIDE_JOBS)), 640)
        self.assertEqual(len(WIDE_JOBS)*WIDE_POPULATION*WIDE_GENERATIONS, 2_621_440)
        self.assertEqual({j[2] for j in WIDE_JOBS}, set(range(3, 13)))
        self.assertNotIn('transfer', {j[1] for j in WIDE_JOBS})

    def test_wide_confirms_recovery_without_a_distortion_hit(self):
        designs = [{'design': n} for n in ('both', 'one polarity')]
        plants = [Plant(4), Plant(8)]
        with TemporaryDirectory() as directory:
            job = verify(Path(directory), designs, plants, 2, 'cpu', 1, False, recovery=True)
            next(job)
            _, _, sample = job.send([[dict(d, plant=i, failed='', status='unmeasured', gain_db=60,
                                           pred_thd=-100-i, pred_imd=-100-i) for d in designs] for i in range(2)])
            self.assertEqual(sample, [(d, plants[0]) for d in designs])
            result = {'status': 'ok', 'thd_db': -100, 'imd_db': -100, 'startup': 'recovered',
                      'clip_positive': 'recovered', 'clip_negative': 'recovered'}
            _, _, confirm = job.send([result, dict(result, clip_negative='timeout')])
            self.assertEqual(confirm, [(designs[0], plants[1])])
            with self.assertRaises(StopIteration) as done:
                job.send([dict(result, clip_positive='timeout')])
            first, second = done.exception.value
            self.assertEqual(first['result'], 'verified')
            self.assertFalse(first['clip_positive'])
            self.assertEqual(second['result'], 'sampled')

    def test_select_confirm_and_resume(self):
        designs = [{'design': n} for n in ('winner', 'sample', 'unstable', 'off_target')]
        plants = [Plant(r) for r in (4, 5, 6, 7, 8, None, 2)]  # Four ordinary loads, one missing estimate, open, stress.
        with TemporaryDirectory() as directory:
            def run():
                return verify(Path(directory), designs, plants, 6, 'cpu', 1, False)

            job = run()
            stage, _, inputs = next(job)
            self.assertEqual(stage, 'scan')
            scans = []
            for _, i, _, _ in inputs:
                checks = []
                for d in designs:
                    failure = 'unstable' if i == 5 and d['design'] == 'unstable' else ''
                    checks.append(dict(d, plant=i, failed=failure, status='safety' if i == 5 else 'unmeasured',
                                       pred_thd=[-120, -100, -120, -125, 'nan', 0, 5][i],
                                       pred_imd=-100 if i == 2 else -125, gain_db=60))
                scans.append(checks)
            stage, _, sample = job.send(scans)
            self.assertEqual(stage, 'switching')
            self.assertEqual(sample, [(d, plants[i]) for d in designs if d['design'] != 'unstable' for i in (0, 1, 2, 4)])

            def measure(d, plant):
                return {'status': 'off_target' if d['design'] == 'off_target' or plant.load_ohm == 2 else 'ok',
                        'thd_db': -100 if d['design'] == 'sample' else -112, 'imd_db': -120,
                        'startup': 'recovered', 'clip_positive': 'timeout', 'clip_negative': 'timeout'}

            _, _, confirm = job.send([measure(*task) for task in sample])
            self.assertEqual(confirm, [(designs[0], plants[3]), (designs[0], plants[6])])
            with self.assertRaises(StopIteration) as done:
                job.send([measure(*task) for task in confirm])
            rows = done.exception.value
            self.assertEqual([r['result'] for r in rows], ['verified', 'sampled', 'rejected', 'rejected'])
            self.assertEqual(rows[0]['stress_failures'], 1)
            self.assertFalse(rows[0]['clip_positive'])
            self.assertEqual(rows[1]['startup'], '')
            with self.assertRaises(StopIteration) as replay:
                next(run())
            self.assertEqual(rows[:2], replay.exception.value[:2])
            # Resume after an interrupted confirmation: retain scans and selected measurements.
            (Path(directory)/'confirm.csv').unlink()
            all_checks = verify(Path(directory), designs, plants, 6, 'cpu', 1, True)
            _, _, confirm_all = next(all_checks)
            self.assertEqual(confirm_all, confirm + [(designs[1], plants[3]), (designs[1], plants[6])])
            with self.assertRaises(StopIteration) as complete:
                all_checks.send([measure(*task) for task in confirm_all])
            self.assertEqual(complete.exception.value[1]['result'], 'verified')
            self.assertGreater(complete.exception.value[1]['excess_db'], 0)
            designs[0]['design'] = 'changed'
            with self.assertRaisesRegex(ValueError, 'finalists changed'):
                next(run())
