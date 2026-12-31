"""Frozen-pair audit: count recovery attractors, then force and classify handoffs."""
import argparse
import csv
import multiprocessing
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

from socd.sim import StabilityStatus, TransientStatus

from .carrier import SCALES
from .carrier_check import GRID, finalists
from .carrier_check import replay as audio
from .generation import run
from .generation_check import OPTIONS
from .paired import BAND, TARGET, amp, delays, seed

HOLDS = (40, 80, 120, 160)
# Pulse, duration in us, phase, post-release voltage before sign reversal.
PANEL = ((1.1, 80, .07, .4), (2., 500, .78, -.4), (1.35, 230, .41, 0.))


def picks(source):
    best = {}
    with source.open() as file:
        for r in csv.DictReader(file):
            label = '-'.join(r[k] for k in ('forms', 'path', 'arch'))
            if r['score'] and (label not in best or float(r['score']) < float(best[label]['score'])):
                best[label] = r
    for r, name, scale in finalists(source.with_name('multimode.csv')):
        if scale == 1 and name.endswith('light-1000'):
            best[r['forms']+'-control-nested'] = dict(r, arch='nested', coordinates=' '.join(map(str, seed(r))))
    return best


def measure(task):
    (label, r), scale = task
    x = np.fromstring(r['coordinates'], sep=' ')
    profile = 'standard' if r['forms'] == 'LFLL' else 'rated'
    nominal = dict(r, arm=profile+'-light-1000', coordinates=' '.join(map(str, x[:-3])), delay=delays(x))
    return audio((nominal, label, scale), multimode=True)


def inventory(safe, delay, *, multimode=False):
    # Search the simple two-edge regime (both widths must exceed the delay).
    opts = replace(OPTIONS, frequency_range_hz=(1e3, .5/delay), harmonics=512, frequency_points=720)
    branches = safe.loop.solve(GRID, options=opts).branches
    full = [b for b in branches if np.array_equal(b.duties, GRID) and b.stable.all()]
    stable = sum(int(b.stable.sum()) for b in branches)
    unresolved = sum(int(np.sum(b.stability_status == StabilityStatus.UNRESOLVED)) for b in branches)
    points = {v: safe.solve(v, options=opts) for v in (0., .1, .2, .3, .4, .5, .6, .7, .8, .84)}
    single = [sum(p.stable for p in s.points) for s in points.values()]
    rails = sum(len(s.rails) for s in points.values())
    unresolved += sum(int(s.unresolved) for s in points.values())
    row = {'stable_duties': stable, 'full': len(full), 'min_modes': min(single), 'max_modes': max(single),
           'rails': rails, 'unresolved': unresolved, 'idle_hz': None, 'pulse_ns': None, 'rho': None, 'eligible': 0}
    if multimode:
        # Check the intended carrier, not the first branch returned by the solver.
        full = [b for b in full if BAND[0] <= b.refined_frequency_hz[-1] <= BAND[1]]
    if full and (multimode or len(full) == 1):
        b = min(full, key=lambda branch: abs(branch.refined_frequency_hz[-1]-500e3))
        idle = b.refined_frequency_hz[-1]
        pulse = min(b.duties/b.refined_frequency_hz)
        modes_ok = min(single) >= 1 if multimode else stable == len(GRID) and min(single) == max(single) == 1
        ok = (modes_ok and not rails and not unresolved
              and BAND[0] <= idle <= BAND[1] and pulse > delay)
        row.update(idle_hz=idle, pulse_ns=pulse*1e9, rho=max(b.spectral_radius), eligible=int(ok))
    return row, points


def transient(model, state, us, voltage):
    # Only rail holds need segmentation. The classifier needs five rising
    # decisions since the last command, even if that command repeated a value.
    voltage_steps = voltage
    if abs(voltage) > 1:
        voltage_steps = [(t, voltage) for t in np.arange(0., us, 32.)*1e-6]
    trace = model.transient(us*1e-6, initial=state, input_voltage=voltage_steps)
    if trace.status != TransientStatus.OK:
        raise ArithmeticError(trace.status.name)
    return trace


def audit(task, *, holds=HOLDS):
    (label, r), scale, load = task
    f, arch, x = r['forms'], r['arch'], np.fromstring(r['coordinates'], sep=' ')
    delay = delays(x)*scale
    normal, safe = (amp(f, arch, x, load, flag, float(r['trim']), scale, mask=r.get('mask')) for flag in (False, True))
    info, _ = inventory(safe, delay)
    info.update(label=label, scale=scale, load=load)
    idle = normal.at_idle(target_frequency_hz=TARGET, options=replace(OPTIONS, harmonics=1500))
    hz = idle.branches[0].refined_frequency_hz.item()
    opts = replace(OPTIONS, harmonics=512)
    levels = (0., .4, -.4)
    targets = {v: normal.solve(v, options=opts) for v in levels}
    fallback = {v: safe.solve(v, options=opts) for v in levels}
    rows = []
    for (level, hold, phase, post), sign in product(PANEL, (-1, 1)):
        v = sign*post
        point = min(targets[v].points, key=lambda p: abs(p.frequency_hz-hz))
        if not point.stable or point.frequency_hz < .7*hz or abs(2*point.duty-1-v) > .02:
            raise ArithmeticError('wrong target')
        # Enter with the bridge and queued decisions of the live nominal loop.
        before = normal.transient((3+phase)/hz, initial=idle._tone_states[0][0])
        if before.status != TransientStatus.OK:
            raise ArithmeticError('initial phase')
        clip = transient(safe, before.final_state, hold, sign*level)
        rail = clip.final_state.bridge == sign and (not len(clip.switching_times_s) or
                                                   clip.switching_times_s[-1] < (hold-5)*1e-6)
        peak = max(abs(clip.final_state.x[2:2+2*len(f):2]))
        alone = transient(safe, clip.final_state, 2000, v)
        rec = fallback[v].classify(alone, target_frequency_hz=info['idle_hz'] or TARGET, rtol=.001)
        for us in holds:
            row = dict(info, level=sign*level, hold_us=hold, post=v, linger_us=us,
                       rail=int(rail), peak=peak, fallback=rec.outcome.name, final='',
                       short=None, handoff_short=None, max_khz=None, confirmed_us=None)
            rows.append(row)
            try:
                part = transient(safe, clip.final_state, us, v)
                tail = transient(normal, part.final_state, 2000-us, v)
                result = targets[v].classify(tail, target_frequency_hz=point.frequency_hz, rtol=.001)
                row['final'] = result.outcome.name
                edges = np.r_[before.switching_times_s-before.duration_s-hold*1e-6,
                              clip.switching_times_s-hold*1e-6, part.switching_times_s,
                              tail.switching_times_s+us*1e-6]
                short = np.diff(edges) < delay
                row['short'] = int(short.any())
                row['handoff_short'] = int((short & (edges[1:] >= us*1e-6)).any())
                if len(part.frequency_hz):
                    row['max_khz'] = max(part.frequency_hz)/1e3
                if not v:
                    check = normal.recovery(idle.branches[0], [0.], duration=(300-us)*1e-6,
                                            initial=part.final_state, rtol=.001)
                    if not check.status[0] and np.isfinite(check.confirmation_s[0]):
                        row['confirmed_us'] = us+check.confirmation_s[0]*1e6
            except (ValueError, ArithmeticError) as exc:
                row['final'] = str(exc)
    return rows


def simplify(task):
    (label, r), mask = task
    f, x = r['forms'], np.fromstring(r['coordinates'], sep=' ')
    summary = {'label': label, 'mask': mask, 'count': mask.bit_count(), 'passed': 0,
               'trials': 0, 'locked': 0, 'rail': 0, 'fallback': 0, 'confirmed': 0,
               'short': 0, 'handoff_short': 0, 'worst_us': None, 'peak': None}
    for load, scale in product((np.inf, 4., 8.), SCALES):
        safe = amp(f, 'same', x, load, True, float(r['trim']), scale, mask=mask)
        info, _ = inventory(safe, delays(x)*scale)
        if not info['eligible']:
            return [summary]
        summary['passed'] += 1
    rows = [v for scale, load in product(SCALES, (4., 8., np.inf))
            for v in audit(((label, dict(r, mask=mask)), scale, load), holds=(40,))]
    times = [v['confirmed_us'] for v in rows if v['confirmed_us'] is not None]
    summary.update(trials=len(rows), locked=sum(v['final'] == 'TARGET' for v in rows),
                   fallback=sum(v['fallback'] == 'TARGET' for v in rows), confirmed=len(times),
                   worst_us=max(times, default=None), peak=max(v['peak'] for v in rows))
    for key in ('rail', 'short', 'handoff_short'):
        summary[key] = sum(v[key] for v in rows)
    return [summary]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--audio', action='store_true')
    mode.add_argument('--simplify', action='store_true')
    args = parser.parse_args()
    multiprocessing.set_start_method('spawn')
    items = picks(args.source).items()
    if args.simplify:
        tasks = ((item, mask) for item in items if item[0].endswith('-down-same')
                 for mask in range(1, 2**len(item[1]['forms'])-1))
        run(simplify, tasks, args.source.with_stem(args.source.stem+'-simplify'), 10)
    elif args.audio:
        tasks = product((it for it in items if '-control-' not in it[0]), SCALES)
        run(measure, tasks, args.source.with_stem(args.source.stem+'-audio'), 14)
    else:
        run(audit, product(items, SCALES, (4., 8., np.inf)), args.source.with_stem(args.source.stem+'-check'), 14)
