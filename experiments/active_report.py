"""Summarize frozen switching results and follow actual parent links through culling."""
import csv
from pathlib import Path
from statistics import median

import numpy as np

from .active_rc import signature
from .parsimony import Pick, dominates


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def ancestry(rows):
    # Count each new, immediately dominated circuit once. Require an actual
    # retained lineage and a new search record (not just better than its parent).
    ancestors, initial, retained, useful = {}, set(), set(), set()
    best, winning_line = np.inf, set()
    for row in rows:
        if not row['score']:
            continue
        ident = row['step']
        lineage = ancestors.get(row['parent'], set())
        score = float(row['score'])
        if score < best:
            best, winning_line = score, lineage
            useful.update(lineage)
        if ident in row['dominated'].split():
            initial.add(ident)
            if ident in row['retained'].split():
                retained.add(ident)
            lineage = lineage | {ident}
        ancestors[ident] = lineage
    return initial, retained, useful, winning_line


def metrics(rows):
    assert {r['load'] for r in rows} == {'4.0', '8.0', 'inf'} and len(rows) == 3
    loaded = [r for r in rows if r['load'] != 'inf']

    def worst(keys):
        return max(float(r[k] or 'inf') for r in loaded for k in keys)

    return (worst(['thd_1000_25', 'thd_1000_50', 'thd_6000_25', 'thd_6000_50']),
            worst(['imd_15', 'imd_20']), worst(['thd_1000_84', 'thd_6000_84']),
            worst(['terminal_1000', 'terminal_6000']),
            all(r['rails'] == r['recovered'] == '2' for r in rows))


def jacobian(pick):
    # Derivatives of log magnitude and unwrapped local phase per 1% of the box.
    x = pick.x
    delta = 1e-5*np.eye(len(x))
    hi, lo = np.minimum(x+delta, 1), np.maximum(x-delta, 0)
    slope = (signature(pick.forms, hi)-signature(pick.forms, lo))/pick.response
    slope *= .01/np.diag(hi-lo)[:, None]
    return np.vstack([slope.real.T*40/np.log(10), np.degrees(slope.imag.T)/3])


def novelty(rows):
    """Replay A's parent pool. Compare a dominated child to the best simpler match."""
    pool, residuals = [], {}
    for r in rows:
        if not r['score']:
            continue
        x = np.fromstring(r['coordinates'], sep=' ')
        p = Pick(int(r['step']), r['forms'], bool(int(r['shunt'])), x, float(r['score']),
                 signature(r['forms'], x[None])[0], float(r['hz']), float(r['rho']),
                 float(r['us']) if np.isfinite(float(r['us'])) and int(r['rail']) else 350.)
        if r['step'] in r['dominated'].split() and r['step'] in r['retained'].split():
            simpler = next(a for a in pool if dominates(a, p))
            basis, singular, _ = np.linalg.svd(jacobian(simpler), full_matrices=False)
            basis = basis[:, singular >= 1.]
            j = jacobian(p)
            residuals[p.step] = np.linalg.norm(j-basis @ (basis.T @ j), 2)
        pool = sorted(pool+[p], key=lambda a: a.score)[:16]
    return residuals


def report(folder):
    rows = read(folder/'parsimony.csv')
    checks = read(folder/'parsimony-check.csv')
    directions = []
    for arm in 'ABCDE':
        group = [r for r in rows if r['arm'] == arm]
        counts, diversity, first, values = [], [], [], []
        for seed in sorted({r['seed'] for r in group}):
            run = [r for r in group if r['seed'] == seed]
            initial, kept, records, final = ancestry(run)
            counts.append((len(initial), len(kept), len(records), int(bool(final))))
            if arm == 'A':
                directions.extend((v, str(k) in records) for k, v in novelty(run).items())
            diversity.append(len({(r['forms'], r['shunt']) for r in run if r['score']}))
            first.append(next((int(r['step'])+1 for r in run if r['score'] and float(r['score']) <= -78), np.nan))
            values.append(metrics([r for r in checks if r['label'] == f'{seed}-{arm}']))
        v = np.array(values)
        print(arm, 'dominated/kept/record/winning lines', np.sum(counts, axis=0), 'structures', median(diversity),
              'reached -78, median batches', np.isfinite(first).sum(), np.nanmedian(first),
              'medians', np.round(np.median(v[:, :4], axis=0), 2),
              'complete', np.isfinite(v[:, 3]).sum(), 'recovered', v[:, 4].sum())
    for threshold in (.5, 1.):
        high = [record for value, record in directions if value >= threshold]
        print('novelty >=', threshold, 'record ancestors', sum(high), '/', len(high))
    trials = read(folder/'refine-rc.csv')
    for method in ('de', 'cma', 'diffuse'):
        for peak in ('0.5', '0.84'):
            best = {}
            for r in trials:
                if r['score'] and r['arm'].endswith(f'-{method}-{peak}'):
                    key = r['forms'], r['seed']
                    if key not in best or float(r['score']) < float(best[key]['score']):
                        best[key] = r
            print(method, peak, len(best), 'median estimate', median(float(r['thd']) for r in best.values()))
    print('label, forms, standard THD/IMD, rated bridge/terminal THD, all six recoveries')
    for file in ('parsimony-check', 'refine-rc-check', 'polish-rc-check', 'active-corners', 'guard-corners'):
        checks = read(folder/f'{file}.csv')
        for label in sorted({r['label'] for r in checks}):
            group = [r for r in checks if r['label'] == label]
            print(label, group[0]['forms'], np.round(metrics(group), 2))


if __name__ == '__main__':
    report(Path('experiments/data'))
