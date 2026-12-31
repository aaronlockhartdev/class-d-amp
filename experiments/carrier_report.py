"""Worst-case results, with failed or missing measurements never counted as passes."""
import sys
from pathlib import Path

import numpy as np

from .active_report import metrics, read
from .carrier import SCALES, limited
from .carrier_check import finalists

DATA = Path(__file__).with_name('data')


def burden(row, hz):
    """Damping branch real power divided by 4 ohm power at equal terminal sine voltage."""
    kind = row['arm'].split('-')[1]
    x = np.fromstring(row['coordinates'], sep=' ')[2+3*len(row['forms']):]
    if kind in ('damped', 'zobel'):
        r, c, l = 10**(1.6*x[-2]), 10**(-7+1.7*x[-1]), 0.
    elif kind in ('light', 'trap'):
        r, c, l = (v.item() for v in limited(x[None], kind == 'trap'))
    else:
        return 0.
    w = 2*np.pi*hz
    return 4*r/(r*r+(w*l-1/(w*c))**2)


def summary(row, checks):
    if len(checks) != 9 or {v['step'] for v in checks} != {row['step']}:
        raise ValueError('incomplete or mismatched replay')
    groups = [metrics([v for v in checks if float(v['scale']) == s]) for s in SCALES]
    worst = np.max([g[:4] for g in groups], axis=0)
    ok = np.isfinite(worst).all() and all(g[-1] for g in groups) and all(
        v['status'] == 'ok' and v['smooth'] == '1' and np.isfinite(float(v['us'])) for v in checks)
    return worst, ok


def report(names):
    print('winner, complete, standard THD/IMD, high bridge/terminal THD, kHz min/max, recovery us, damper % at 20k')
    for name in names:
        checks = read(DATA/f'{name}-check.csv')
        for row, label, scale in finalists(DATA/f'{name}.csv'):
            if scale != 1:
                continue
            group = [v for v in checks if v['label'] == label]
            worst, ok = summary(row, group)
            low = np.min([float(r['min_hz'] or 'nan') for r in group])/1e3
            high = np.max([float(r['max_hz'] or 'nan') for r in group])/1e3
            us = np.max([float(r['us'] or 'inf') for r in group])
            print(label, ok, np.round(worst, 2), round(low, 1), round(high, 1), round(us, 1),
                  round(100*burden(row, 20e3), 2))


if __name__ == '__main__':
    report(sys.argv[1:] or ('carrier', 'connections', 'damping', 'limited'))
