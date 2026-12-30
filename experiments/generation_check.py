"""Replay sampled graph winners with the simulator's harmonic scan and switching THD."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from socd.sim import Amplifier, SolverOptions

from .circuits import plant, sample
from .generation import GRAPHS, run
from .growth import build_system

OPTIONS = SolverOptions(frequency_range_hz=(5e3, 1.5e6), harmonics=256, frequency_points=400)
GRID = np.linspace(.08, .5, 22)


def panel(folder):
    groups = defaultdict(list)
    for name in ('passive', 'growth'):
        with (folder / f'generation-{name}.csv').open() as file:
            for row in csv.DictReader(file):
                if not row['radius']:
                    continue
                if name == 'passive':
                    key = ('small' if int(row['graph']) < 61 else 'large', row['arm'])
                else:
                    key = (row['method'], row['seed'], len(row['stages'])//2)
                groups[key].append(row)
    rng = np.random.default_rng(1817)
    for key, rows in groups.items():
        size = 10 if len(key) == 2 else 4
        for i in rng.choice(len(rows), min(size, len(rows)), replace=False):
            yield rows[i]


def amplifier(row, load, switch=-1):
    idx = int(row['graph'])
    if 'arm' in row:
        graph = GRAPHS[idx]
        u = np.random.default_rng([2718, idx]).random((256, sum(map(len, graph))+1))
        values = sample(graph, u[[int(row['pick'])], :-1], row['arm'] != 'A')
        system = plant(graph, values, load)
    else:
        s = row['stages']
        stages = tuple((s[i], int(s[i+1])) for i in range(0, len(s), 2))
        u = np.fromstring(row['coordinates'], sep=' ')[None]
        system = build_system((idx, stages), u, load, switch)
    a, b, c = (x[0] for x in system)
    return Amplifier(a, np.column_stack((b, 0*b)), c, [[0, -1], [0, 0]], float(row['delay_s']))


def check(row):
    switch = int(row.get('switch', -1))
    out = {k: row.get(k) for k in ('graph', 'arm', 'seed', 'method', 'step', 'stages')}
    out.update(checks=0, status='ok', radius=0., thd_db=None, amplitude=None)
    for config in ([-1] if switch == -1 else [-1, switch]):
        for load in (4., 8., np.inf):
            amp = amplifier(row, load, config)
            branches = amp.loop.solve(GRID, options=OPTIONS).branches
            stable = [b for b in branches if b.duties[-1] == .5 and b.stable[-1]]
            if len(stable) != 1:
                out['status'] = f'idle count {len(stable)} at {load}, switch {config}'
                return [out]
            b = stable[0]
            hz = b.refined_frequency_hz[-1]
            if not (400e3 <= hz <= 650e3 and np.array_equal(b.duties, GRID) and b.stable.all()):
                out['status'] = f'branch at {load}, switch {config}'
                return [out]
            if load == 4 and config == -1 and not np.isclose(hz, float(row['hz']), rtol=1e-6):
                out['status'] = 'carrier mismatch'
                return [out]
            out['checks'] += 1
            out['radius'] = max(out['radius'], b.spectral_radius.max())
    amp = amplifier(row, 4.)
    try:
        idle = amp.at_idle(target_frequency_hz=float(row['hz']), options=OPTIONS)
        tone = idle.distortion(1e3, .5/abs(idle.response(1e3)))
        out.update(thd_db=tone.thd_db, amplitude=tone.amplitudes[0])
        if not .49 <= tone.amplitudes[0] <= .51 or not np.isfinite(tone.thd_db):
            out['status'] = 'tracking'
    except (ArithmeticError, ValueError) as error:
        out['status'] = str(error)
    return [out]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--folder', type=Path, default=Path('runs'))
    args = parser.parse_args()
    run(check, panel(args.folder), args.folder/'generation-check.csv', args.workers)
