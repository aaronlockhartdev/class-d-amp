"""Post-selection diagnostics. Remove wires, not stages; never feed these rows back into selection."""
import argparse
import multiprocessing
from pathlib import Path

import numpy as np

from .challenge import frequencies, in_band
from .generation import run
from .graph import metrics, wires
from .graph_check import freeze
from .study import ERRORS


def variants(x, n):
    w = wires(x, n)
    # For single-wire networks, removal of all added wires is the single cut.
    if np.count_nonzero(w[:, (0, 4)]) > 1:
        for j, column in zip(*np.nonzero(w[:, (0, 4)]), strict=True):
            v = x.copy()
            wires(v, n)[j, 0 if column == 0 else 4] = 0.
            yield ('minus' if column == 0 else 'plus')+str(j+1), v
    v = x.copy()
    wires(v, n)[:, :5] = 0.
    yield 'all', v


def ablate(r, *, cuts=variants):
    f, arch = r['forms'], r['arch']
    x = np.fromstring(r['coordinates'], sep=' ')
    rows = []
    for cut, v in cuts(x, len(f)):
        row = {**{k: r[k] for k in ('arm', 'seed', 'forms', 'step')}, 'cut': cut, 'status': 'ok',
               'hz': None, 'loss_before': r['loss'], 'loss': None, 'change_db': None,
               'thd50': None, 'thd84': None, 'imd': None, 'mohm': None, 'reject_db': None}
        rows.append(row)
        try:
            hz = frequencies(f, arch, v[None], False)[0]
            row['hz'] = hz[0]
            if not in_band(hz):
                row['status'] = 'out of band' if hz.min() else 'performance screen'
                continue
            if not frequencies(f, arch, v[None], True).min():
                row['status'] = 'recovery screen'
                continue
            # Recalibrate at 1 kHz only. No component, detector or delay retuning.
            m = metrics(f, arch, v[None])[0]
            if not np.isfinite(m).all():
                row['status'] = 'response screen'
                continue
            row.update(loss=m[0], change_db=m[0]-float(r['loss']), thd50=m[1], thd84=m[2],
                       imd=m[3], mohm=m[4], reject_db=m[5])
        except ERRORS as exc:
            row['status'] = str(exc) or type(exc).__name__
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    args = parser.parse_args()
    multiprocessing.set_start_method('spawn')
    run(ablate, (r for r in freeze(args.source) if r['arm'] != 'cascade'), args.source.with_stem('graph-ablate'), 4)
