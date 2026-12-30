"""Quick paired propagation-delay pilot against archived fixed-delay picks."""
import argparse
from concurrent.futures import as_completed
from itertools import product
from pathlib import Path

from socd._files import run_directory
from socd.opt.benchmark import _csv

from .global_depth import FAMILIES, GENERATIONS, LEVELS, SEEDS, checkpoint, optimize
from .joint_filter import BASE, PEAK, compute_args, pool_for
from .pilot_validation import read
from .single_depth import report

FLOORS_NS = (100, 75, 50, 25)
SEED, PANEL = SEEDS[0], 1487
BUDGET = 32*GENERATIONS
ARMS = ('A', 'E')


def controls():
    # The two validation panels contain the same frozen picks. Ignore all validation metrics.
    rows = read(Path(__file__).with_name('data')/'max-delay.csv')
    for r in rows:
        if (int(r['seed']), int(r['budget']), r['panel']) != (SEED, BUDGET, '1484'):
            continue
        assert r['feasible'] == 'True' and int(r['index']) < BUDGET
        yield dict(family=r['family'], arm=r['arm'], seed=SEED, index=int(r['index']),
                   **{k: float(r[k]) for k in ('f0_hz', 'z0_ohm', 'l_h', 'c_f', 'ripple_bound',
                                              'estimate_db', 'gain_db', 'cost')},
                   feasible=True, coordinates=r['coordinates'], min_delay_ns=None,
                   delay_s=BASE.delay_s, budget=BUDGET)


def run(root, workers, *, gpu_workers=0):
    frozen = list(controls())
    assert {(r['family'], r['arm']) for r in frozen} == set(product(FAMILIES, ARMS))
    run_directory(root, 'delay-floor', {'seed': SEED, 'panel': PANEL, 'budget': BUDGET, 'peak': PEAK,
                                        'levels': {a: LEVELS[a] for a in ARMS}, 'floors_ns': FLOORS_NS,
                                        'control': 'data/max-delay.csv', 'tolerance': .05, 'gpu_workers': gpu_workers})
    with pool_for(workers, gpu_workers) as pool:
        jobs = {pool.submit(optimize, family, SEED, arm, min_delay_ns=floor): (family, arm, floor)
                for family, arm, floor in product(FAMILIES, ARMS, FLOORS_NS)}
        starts, picks = {}, {}
        for future in as_completed(jobs):
            family, arm, floor = key = jobs[future]
            rows = future.result()
            assert len(rows) == BUDGET
            start = [(r['coordinates'], r['f0_hz'], r['z0_ohm']) for r in rows[:32]]
            assert start == starts.setdefault(family, start)
            _csv(root/f'{family}-{arm}-{floor}.csv', rows)
            pick = checkpoint(rows, BUDGET)
            if pick is not None:
                picks[key] = dict(pick, budget=BUDGET)
            print(*key, f"{pick['delay_s']*1e9:.2f} ns" if pick else 'infeasible', flush=True)
        frozen.extend(picks[k] for k in jobs.values() if k in picks)
        _csv(root/'frozen.csv', frozen)
    with pool_for(workers) as pool:
        report(root, pool, frozen, (PANEL,), imd=True)
    print(f'Saved {root}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    compute_args(parser)
    args = parser.parse_args()
    run(args.out, args.workers, gpu_workers=args.gpu_workers)
