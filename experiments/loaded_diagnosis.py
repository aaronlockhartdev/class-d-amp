"""Read-only plant ablations and local probes. Never imported by the optimizer."""
import multiprocessing
from dataclasses import replace
from pathlib import Path

import numpy as np

from socd.sim import Amplifier

from .carrier import limited
from .challenge import CENTER, DEAD_US, FREQ
from .evolution_check import prune, qualify
from .generation import run
from .generation_check import OPTIONS
from .graph import probes
from .loaded import ARCH, ARMS, ISLANDS, SEEDS
from .loaded_check import CORNERS, PATTERNS, freeze
from .paired import delays
from .parts_plant import PINS, C, R, compile_net, links
from .scratch_check import freeze as scratch
from .study import ERRORS, TRAIN, encode
from .study_plant import Corner, system, trials

DATA = Path(__file__).with_name('data')
OUT = Path('runs/diagnosis.csv')


def restore(x):
    """Counterfactual only: represent the old branch with two legal primitives."""
    y = x.copy()
    a = links(y)
    node = min(set(range(5, PINS+1))-set(a[:, :2].ravel()))
    i, j = np.flatnonzero(a[:, 2] == 0)[:2]
    rd, cd, _ = limited(x[None, -5:-3], False)
    a[i] = node, -1, R, np.log10(rd[0]-.1)  # The contact already contributes 100 mΩ.
    a[j] = node, 0, C, np.log10(cd[0])
    return y


def history():
    for r in scratch(DATA/'scratch.csv'):
        if r['seed'] not in ('11023', '11028'):
            continue
        raw = np.fromstring(r['coordinates'], sep=' ')
        assert not np.any(links(raw)[:, :2] == -3)
        x = prune(raw)
        variants = [('original', x), ('undamped', x), ('loaded', x), ('restored', restore(x))]
        native = prune(raw, loaded=True)
        if not np.array_equal(x, native):
            variants.append(('loaded-all', native))
        for label, y in variants:
            n = int(y[-1])
            arch = r['arch'] if label in ('original', 'undamped') else ARCH
            yield dict(r, arm=label, forms='A'*n, channels=str(n), arch=arch, coordinates=encode(y))


def circuit(r, corner, safe=False):
    x = np.fromstring(r['coordinates'], sep=' ')
    n = len(r['forms'])
    loaded = r['arch'] == ARCH
    losses = {} if loaded else None
    a, b, c = compile_net(n, x[None], corner, safe, float(r['trim']), loaded=loaded, losses=losses)
    if r['arm'] == 'undamped':
        # Undo -(out-vd)/(Rd*Cout) in the terminal KCL and delete the isolated capacitor.
        d = 2+3*n+PINS
        a[:, 1, 1] += a[:, 1, d]
        a = np.delete(np.delete(a, d, axis=1), d, axis=2)
        b, c = np.delete(b, d, axis=1), np.delete(c, d, axis=1)
    if r['arm'] == 'ideal-sense':
        # Replace the sense state by actual current; remove the 10 mΩ series drop.
        assert losses['shunt'][0] == .01
        a[:, :, 0] += a[:, :, -3]
        a[:, 0, 0] += .01*b[:, 0, 0]
        a = np.delete(np.delete(a, -3, axis=1), -3, axis=2)
        b, c = np.delete(b, -3, axis=1), np.delete(c, -5, axis=1)
        losses = None
    return (a, b, c), losses, delays(x)*corner.scale


def response(abc, gain, delay):
    a, b, c = abc
    s = 2j*np.pi*FREQ
    open_states = np.linalg.solve(s[:, None, None]*np.eye(a.shape[-1])-a, b)
    loop = gain*np.exp(-s*delay)*np.einsum('i,fi->f', c[0, :-2], open_states[:, :, 0])
    sensitivity = 1/(1+loop)
    command = -gain*np.exp(-s*delay)*sensitivity*np.einsum('i,fi->f', c[0, :-2], open_states[:, :, 1])
    driven = open_states[:, :, 1]+command[:, None]*open_states[:, :, 0]
    return loop, sensitivity, driven, open_states[:, 1, 0]


def measure(r):
    abc, losses, delay = circuit(r, Corner(4.))
    a, b, c = abc
    amp = Amplifier(a[0], b[0], c[:, :-2], c[:, -2:], delay)
    idle = amp.at_idle(target_frequency_hz=CENTER, options=replace(OPTIONS, harmonics=1500))
    branch = idle.branches[0]
    gain = branch.dc_gain.item()
    ref, z, disturbance = probes(abc, np.array([gain]), np.array([delay]), losses=losses)
    loop, sens, driven, plant = response(abc, gain, delay)
    np.testing.assert_allclose(plant*sens, disturbance[0], atol=1e-8)
    np.testing.assert_allclose(driven[:, 1], ref[0], atol=1e-8)
    n = len(r['forms'])
    summary = {'seed': r['seed'], 'arm': r['arm'], 'amps': n, 'idle_khz': branch.refined_frequency_hz.item()/1e3,
               'mohm': 1e3*abs(z).max(), 'reject_db': -20*np.log10(abs(disturbance).max()),
               'power_pct': 100*losses['fraction'][0] if losses is not None else None,
               'peak_linear': .84*abs(driven[:, 2:2+2*n:2]).max(),
               'thd50': None, 'thd84': None, 'imd': None, 'error': ''}
    for hz in (20, 1000, 6000, 20000):
        i = np.flatnonzero(FREQ == hz)[0]
        for label, v in [('loop', loop[i]), ('s', sens[i]), ('t', 1-sens[i])]:
            summary[f'{label}_{hz}_db'] = 20*np.log10(abs(v))
        summary[f'phase_{hz}_deg'] = np.angle(loop[i], deg=True)
    try:
        c[1] = 0.
        c[1, -2] = 1.
        bench = replace(idle, amp=Amplifier(a[0], b[0], c[:, :-2], c[:, -2:], delay))
        gains = abs(bench.response([6e3, 19e3, 20e3]))
        for label, level in [('thd50', .5), ('thd84', .84), ('imd', .2)]:
            if label == 'imd':
                tone = bench.imd((19e3, 20e3), level/gains[1:], bandwidth_hz=22e3)
                value, count = tone.imd_db, 2
            else:
                tone = bench.distortion(6e3, level/gains[0], bandwidth_hz=22e3)
                value, count = tone.thd_db, 1
            if (not np.isfinite(value) or tone.switching_frequency_hz < 200e3 or tone.max_switching_gap_s > 8e-6
                    or abs(tone.amplitudes[:count]/level-1).max() > .01):
                raise ArithmeticError(label+' carrier or tracking')
            summary[label] = value
    except ERRORS as exc:
        summary['error'] = str(exc)
    return [summary]


def training(r):
    x = np.fromstring(r['coordinates'], sep=' ')
    policy = np.fromstring(r['policy'], sep=' ')
    rows = []
    for corner, patterns in TRAIN:
        row = {'seed': r['seed'], 'arm': r['arm'], 'ohms': corner.ohms, 'lot': corner.lot, 'relaxed': None,
               'strict': None, 'peak_clip_us': None, 'peak_slew_us': None, 'error': ''}
        try:
            plant = system(r['forms'], r['arch'], x, corner, float(r['trim']), 5.)
            args = (plant, corner, patterns, policy, len(r['forms']))
            _, _, relaxed = trials(*args, dead_us=DEAD_US, wired=True)
            _, values, strict = trials(*args, dead_us=DEAD_US, wired=True, strict=True)
            clean = [abs(p[1]) <= 1 for p in patterns]
            row.update(relaxed=relaxed.sum(), strict=strict.sum(), peak_clip_us=values[clean, 4].max(initial=0),
                       peak_slew_us=values[clean, 5].max(initial=0))
        except ERRORS as exc:
            row['error'] = str(exc)
        rows.append(row)
    return rows


def panel(task):
    row, = qualify(task, patterns=PATTERNS)
    row.setdefault('settling_us', None)
    return [row]


def recent():
    return freeze(DATA/ISLANDS.name, arms=ARMS, seeds=SEEDS, arch=ARCH)


if __name__ == '__main__':
    multiprocessing.set_start_method('spawn')
    variants = list(history())
    replay = [r for r in variants if r['arm'] != 'undamped']
    current = recent()
    ideal = [dict(r, arm='ideal-sense') for r in current
             if np.any(links(np.fromstring(r['coordinates'], sep=' '))[:, :2] == -3)]
    run(measure, variants+current+ideal, OUT, 6)
    run(training, replay, OUT.with_stem('diagnosis-training'), 6)
    run(panel, ((r, c) for r in replay for c in CORNERS), OUT.with_stem('diagnosis-panel'), 8)
