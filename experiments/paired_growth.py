"""Screen a bare L controller before attaching any downstream correction stages."""
import argparse
import multiprocessing
from pathlib import Path

import numpy as np

from .carrier import SCALES, circuit, model, scores
from .carrier_check import finalists
from .directed_growth import release
from .generation import evaluate, run
from .paired import BAND, TARGET, handoff, seed
from .parsimony import SCAN


def grow(task):
    parents, key = task
    rng = np.random.default_rng(key)
    core = rng.random((32, 7))
    core[:, 2:4] = [.42, .12]+core[:, 2:4]*[.25, .36]
    delay = (53+89*rng.random(len(core)))*1e-9

    def system(load, keep):
        a, b, c = circuit('L', 'light', core[keep], load)
        return a, b[:, :, 0], c[:, :, :-2]

    ok = np.ones(len(core), bool)
    for scale in SCALES:
        _, _, _, ok, _ = evaluate(system, 0, core[:, 0], np.where(ok, delay*scale, np.nan), BAND)
    rows, keep = [], []
    for i, x in enumerate(core):
        row = {'seed': key, 'index': i, 'stage': 'L', 'origin': 'core', 'stable': int(ok[i]),
               'thd': None, 'imd': None, 'us': None, 'peak': None, 'trim': None, 'delay': delay[i],
               'coordinates': ' '.join(map(str, x))}
        rows.append(row)
        if not ok[i]:
            continue
        times = []
        for load in (4., np.inf):
            a = model('L', 'light', x, delay[i], load)
            idle = a.at_idle(target_frequency_hz=TARGET, options=SCAN)
            us, rail = release(a, idle, a, 1.5, 160e-6)
            if not rail or not np.isfinite(us):
                break
            times.append(us)
        else:
            row['us'] = max(times)
            keep.append(i)
    if not keep:
        return rows
    # Hold the core and propagation delay fixed; the gain trim is set only
    # after attaching the correction. The two children share each random draw.
    correction = .12+.68*rng.random((len(keep), 9))
    for source in ('fresh', 'donor'):
        for forms in ('LFF', 'LFLL'):
            tail = correction[:, :3*(len(forms)-1)]
            if source == 'donor':
                tail = np.tile(parents[forms][5:-5], (len(keep), 1))
            u = np.column_stack((core[keep, :5], tail, core[keep, 5:]))
            (loss, thd, imd), _ = scores(forms, 'light', u, delay[keep], BAND, forms == 'LFLL', multimode=True)
            for j, i in enumerate(keep):
                row = dict(rows[i], stage=forms, origin=source, stable=int(loss[j] < 0), us=None,
                           coordinates=' '.join(map(str, u[j])))
                rows.append(row)
                if loss[j] >= 0:
                    continue
                row.update(thd=thd[j], imd=imd[j])
                pair = np.r_[u[j], (delay[i]*1e9-53)/89, 0., 0.]
                try:
                    trim, us, peak = handoff(forms, 'nested', pair)
                except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                    continue
                row.update(trim=trim, us=us, peak=peak)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('--out', type=Path, default=Path('runs/paired-growth.csv'))
    args = parser.parse_args()
    multiprocessing.set_start_method('spawn')
    parents = {r['forms']: seed(r) for r, label, scale in finalists(args.source)
               if scale == 1 and label.endswith('light-1000')}
    run(grow, ((parents, key) for key in range(8201, 8217)), args.out, 8)
