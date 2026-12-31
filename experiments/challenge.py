"""Matched hard-gate vs soft-target pilot with a common final carrier requirement."""
import argparse
import multiprocessing
from pathlib import Path

import numpy as np
from numba import njit

from socd.sim import Loop

from .active_rc import components
from .carrier import limited
from .generation import modes, residual, root, run, screen
from .paired import BAND, delays
from .parsimony import SCAN
from .priorities import breed
from .study import BASE, ERRORS, encode, initial, tasks, tune
from .study_plant import Corner, matrices

WINDOW = (450e3, 550e3)
CENTER = 500e3
SEEDS = range(8621, 8629)
FORMS = ('LFF', 'LFLL')
ARMS = ('hard', 'target')
N, STEPS = 32, 12
DEAD_US = .020
FREQ = np.unique(np.r_[np.geomspace(20., 20000., 49), 1000., 6000.])


def physical(u):
    # Map onto the existing study coordinate system, not its original bounds.
    x = u.copy()
    r = 10**(1.1*u[:, -5])
    # Cap the nominal shunt at 2%, reserving margin for +5% C, +1% R.
    fraction = (.2+.8*u[:, -4])*np.sqrt((40-r)/(200-r))/1.06
    x[:, -4] = (fraction-.2)/.8
    x[:, -3] *= 147/89  # 53–200 ns, including the fitted 172.835 ns delay
    return x


def burden(x):
    r, c, _ = limited(x[:, -5:-3], False)
    return 4*r/(r*r+(1/(2*np.pi*20e3*c))**2)


def modal(f, arch, x, load, recovery):
    a, b, c = matrices(f, arch, x, Corner(load), recovery)
    return modes((a, b[:, :, 0], np.broadcast_to(c[:, :-2], (len(a), 2, a.shape[1]))))


@njit(cache=True)
def aim(poles, weights, targets, coord):
    for i, hz in enumerate(targets):
        lo, hi = 53e-9, 200e-9
        left = residual(poles[i], weights[i], .5, hz, lo)
        if left*residual(poles[i], weights[i], .5, hz, hi) <= 0:
            d = root(poles[i], weights[i], .5, 0., lo, hi, left, hz)
            coord[i] = (d*1e9-53)/147


def frequencies(f, arch, x, recovery, scale=1., *, observe=None):
    out = np.zeros((len(x), 3))
    keep = np.arange(len(x))
    for j, load in enumerate((4., 8., np.inf)):
        if not len(keep):
            break
        rows = screen(*modal(f, arch, x[keep], load, recovery), delays(x[keep])*scale, BAND, CENTER, 211e-9)
        valid = rows[:, 3] < 1
        if observe is not None:
            observe(keep, rows)
        if recovery:
            valid &= rows[:, 5] == 0
            if arch != 'net:loaded':
                valid &= rows[:, 2] == 0
        keep = keep[valid]
        out[keep, j] = rows[valid, 4]
    return out


def in_band(hz):
    return np.all((hz >= WINDOW[0]) & (hz <= WINDOW[1]), axis=-1)


def rejection(loop, gain, z, admittance):
    # Both controllers sense only terminal voltage. Inject 1 V in series with
    # the bridge, or equivalently 1/Z A at the terminal. Not supply PSRR.
    transfer = 1/((1+z*admittance)*(1+gain*loop.response(FREQ)))
    return abs(transfer*z), -20*np.log10(abs(transfer))


def estimates(f, arch, x, *, duty_points=9):
    a, b, c = matrices(f, arch, x, Corner(4.), False)
    loop = Loop(a, b[:, :, 0], c[0, :-2], delay=delays(x))
    scan = loop.characterize((.08, .92), target_frequency_hz=CENTER, mode='screen', options=SCAN, duty_points=duty_points)
    thd, high = (scan.estimate_distortion(6e3, level, bandwidth_hz=22e3).thd_db for level in (.5, .84))
    imd = scan.estimate_imd((19e3, 20e3), (.2, .2), bandwidth_hz=22e3).imd_db
    pos = np.argmin(abs(scan.sweep.duties-.5), axis=1)
    gain = np.take_along_axis(scan.sweep.dc_gain, pos[:, None], axis=1)
    return (a, b, c), loop, gain, thd, high, imd


def metrics(f, arch, x):
    _, loop, gain, thd, high, imd = estimates(f, arch, x)
    ind, cap, _ = components(f, x[:, :-5])
    rd, cd, _ = limited(x[:, -5:-3], False)
    s = 2j*np.pi*FREQ
    z = .03+s*ind[:, None]
    y = .2501+s*cap[:, None]+1/(rd[:, None]+1/(s*cd[:, None]))
    zout, reject = rejection(loop, gain, z, y)
    mohms, db = 1000*zout.max(axis=1), reject.min(axis=1)
    # Fixed minimax shortfall in dB; retain pressure on the other objectives.
    gaps = np.stack((thd+110, high+100, imd+115, 20*np.log10(mohms/3), 60-db))
    loss = gaps.max(axis=0)+.1*gaps.mean(axis=0)
    return np.column_stack((loss, thd, high, imd, mohms, db))


def select(pool, arm):
    # Entries: score, 3 idle frequencies, genome, policy, highest ancestral Hz.
    legal = sorted((p for p in pool if in_band(p[1])), key=lambda p: p[0])
    if arm == 'hard':
        return legal[:6]
    if arm != 'target':
        raise ValueError(arm)
    reserved = legal[:3]
    others = [p for p in pool if all(p is not q for q in reserved)]
    return reserved+sorted(others, key=lambda p: p[0]+12*max(abs(np.log2(p[1]/CENTER))))[:6-len(reserved)]


def search(task):
    seed, f, arm, donors = task
    n = len(f)
    pool, rows = [], []
    for step in range(STEPS):
        rng = np.random.default_rng([seed, n, step])
        arch = ('same', 'switch', 'same', 'nested')[step % 4]
        u = initial(f, donors, rng, N)
        ancestor = np.zeros(N)
        policies = [BASE]*N
        if pool:
            for i in range(4, N):
                _, _, center, policies[i], ancestor[i] = pool[rng.integers(len(pool))]
                u[i] = 1-abs((center+rng.normal(size=len(center))*rng.choice([.008, .025, .07])) % 2-1)
        # Both arms get the same directed mutation. Keep half free to drift.
        block = u[::2]
        p, c, _ = modal(f, arch, physical(block), 4., False)
        aim(p, c, rng.uniform(475e3, 535e3, len(block)), block[:, -3])
        x = physical(u)
        hz = frequencies(f, arch, x, False)
        legal = in_band(hz)
        eligible = legal if arm == 'hard' else hz.min(axis=1) > 0
        ids = np.flatnonzero(eligible)
        if len(ids):
            ids = ids[frequencies(f, arch, x[ids], True).min(axis=1) > 0]
        row = {'seed': seed, 'forms': f, 'arm': arm, 'step': step, 'arch': arch, 'draws': N,
               'in_band': legal.sum(), 'paired': len(ids), 'tested': 0, 'passed': 0, 'outside_parents': 0,
               'loss': None, 'thd50': None, 'thd84': None, 'imd': None, 'mohm': None, 'reject_db': None,
               'hz': None, 'ancestor_hz': None, 'burden': None, 'trim': None, 'policy': None, 'coordinates': None}
        rows.append(row)
        if not len(ids):
            continue
        m = metrics(f, arch, x[ids])
        order = [i for i in np.argsort(m[:, 0]) if np.isfinite(m[i]).all()]
        short = [i for i in order if legal[ids[i]]][:2]
        short += [i for i in order if i not in short][:4-len(short)]
        if not short:
            continue
        robust = np.ones(len(short), bool)
        for scale in (.95, 1.05):
            for state in (False, True):
                robust &= frequencies(f, arch, x[ids[short]], state, scale).min(axis=1) > 0
        for j, ok in zip(short, robust, strict=True):
            if not ok:
                continue
            i = ids[j]
            row['tested'] += 1
            try:
                trim, policy, score = tune(f, arch, x[i], (BASE, breed(policies[i], rng, n+3)), dead_us=DEAD_US)
            except ERRORS:
                continue
            if score[0]:
                continue
            row['passed'] += 1
            loss, thd, high, imd, z, db = m[j]
            pool.append((loss, hz[i], u[i], policy, max(ancestor[i], max(hz[i]))))
            if legal[i] and (row['loss'] is None or loss < row['loss']):
                row.update(loss=loss, thd50=thd, thd84=high, imd=imd, mohm=z, reject_db=db, hz=hz[i, 0],
                           ancestor_hz=ancestor[i], burden=burden(x[i:i+1])[0], trim=trim,
                           policy=encode(policy), coordinates=encode(x[i]))
        pool = select(pool, arm)
        row['outside_parents'] = sum(not in_band(p[1]) for p in pool)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('--out', type=Path, default=Path('runs/challenge.csv'))
    args = parser.parse_args()
    multiprocessing.set_start_method('spawn')
    donors = next(tasks(args.source))[3]
    run(search, ((s, f, arm, donors) for s in SEEDS for f in FORMS for arm in ARMS), args.out, 14)
