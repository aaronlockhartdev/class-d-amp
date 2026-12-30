"""Find a reduced feedback path inside each frozen distortion-compliant exchange pick."""
import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from socd._files import run_directory
from socd.opt.architecture import _factors
from socd.opt.benchmark import _csv
from socd.sim import Amplifier, TransientStatus

from .clip_release import VERIFY, carrier_at_deadline, panel
from .pilot_validation import read
from .representations import space
from .speakers import DATA, holdout

OPTIONS = replace(VERIFY, frequency_range_hz=(1e3, 1.5e6), frequency_points=600)


def architecture(family):
    return space(8 if family == 'current' else 6, family)


def winners():
    return {r['parent'].split('-')[1]: np.array(json.loads(r['coordinates'])) for r in read(DATA/'exchange.csv')
            if r['arm'] == 'exchange' and float(r['worst_db']) <= 0}


def factors(model, x):
    coords = model._coordinates(x[None])
    paths = []
    for path in model.paths:
        p, kp = _factors(path.poles, coords, 1)
        z, kz = _factors(path.zeros, coords, 1)
        paths.append((np.ravel(p), np.ravel(z), (kp/kz*next(coords)).item()))
    return paths


def subsets(roots):
    # Mask bits index whole real factors, not individual conjugate roots.
    groups = [1 if r.imag == 0 else 2 for r in roots if r.imag >= 0]
    return [np.repeat([(mask >> i) & 1 for i in range(len(groups))], groups).astype(bool)
            for mask in range(2**len(groups))]


def splits(paths):
    poles, zeros, _ = paths[0]
    for i, keep in enumerate(subsets(poles)):
        for current in (('keep', 'off', 'dc') if len(paths) == 2 else ('off',)):
            if keep.all() and (len(paths) == 1 or current == 'keep'):
                continue
            for j, top in enumerate(subsets(zeros)):
                if 0 <= keep.sum() - top.sum() <= len(poles) - len(zeros):
                    yield ('cascade', i, j, current)
            if keep.any() and not keep.all():
                yield ('parallel', i, -1, current)


def section_gain(p, z):
    # Unit DC gain (1 kHz normalization for the integrator).
    return np.prod(np.where(p == 0, 2*np.pi*1e3, abs(p)))/np.prod(abs(z))


def residues(p, z, gain):
    # All three designs have simple poles. Keep complex pairs together in a real basis.
    return np.array([gain*np.prod(root-z)/np.prod(root-p[p != root]) for root in p])


def circuits(plant, model, x, split, *, injection=None, capacitor=False, middle=None, recovery_khz=None):
    kind, i, j, current = split
    if (middle is not None or recovery_khz is not None) and (
            kind != 'cascade' or (len(model.paths) == 2 and current != 'keep')):
        raise ValueError('staged and retuned bypass require a cascade with current sensing unchanged')
    paths = factors(model, x)
    p, z, gain = paths[0]
    keep = subsets(p)[i]
    a0, b0 = plant.matrices(1, 2)
    n = b0.shape[1]
    size = n + model.order - 2
    # Last column is the reference. Physical states first, then retained and disconnected states.
    a = np.zeros((size, size+1))
    a[:n, :n] = a0[0]
    b = np.zeros(size)
    b[:n] = b0[0]
    coil, voltage, ref = np.eye(size+1)[[0, 1, -1]]
    error = model.paths[0].reference == 'error'
    if injection is not None and not error:
        raise ValueError('mixing requires the voltage-error reference as a basis')
    alpha, beta, *extra = injection if injection is not None else (float(error), float(not error))
    if extra and (kind != 'cascade' or len(extra) != 1+size-n):
        raise ValueError('expected a cascade midpoint and one tap per controller state')
    sensor = voltage-alpha*ref
    cursor = n

    def block(source, poles, weights, direct):
        nonlocal cursor
        out = direct*source
        for pole, weight in zip(poles, weights, strict=True):
            if pole.imag < 0:
                continue
            scale = max(abs(pole), 2*np.pi*1e3)
            k = cursor
            a[k] = scale*source
            a[k, k] = pole.real
            if pole.imag:
                a[k, k+1], a[k+1, k], a[k+1, k+1] = -pole.imag, pole.imag, pole.real
                out[k:k+2] = 2*np.array([weight.real, -weight.imag])/scale
                cursor += 2
            else:
                out[k] = weight.real/scale
                cursor += 1
        return out

    if kind == 'cascade':
        top = subsets(z)[j]
        g = section_gain(p[keep], z[top])
        inner = block(sensor, p[keep], residues(p[keep], z[top], g), g if keep.sum() == top.sum() else 0.)
        if extra:
            inner -= extra[0]*ref
    else:
        weights = residues(p, z, gain)
        inner = block(sensor, p[keep], weights[keep], gain if len(p) == len(z) else 0.)
    sense = np.zeros_like(inner)
    if len(paths) == 2:
        pc, zc, gc = paths[1]
        if current == 'keep':
            sense = block(coil, pc, residues(pc, zc, gc), gc)
        elif current == 'dc':
            sense = coil*(gc*zc[0]/pc[0]).real
    cut = cursor
    reduced = inner + sense
    if kind == 'cascade':
        if middle is not None:
            pm, zm = subsets(p)[middle[0]], subsets(z)[middle[1]]
            if (extra or (pm & keep).any() or (zm & top).any() or not 0 < pm.sum() < (~keep).sum()
                    or pm.sum() != zm.sum()):
                raise ValueError('expected a separate equal-degree middle section without extra taps')
            gm = section_gain(p[pm], z[zm])
            inner = block(inner, p[pm], residues(p[pm], z[zm], gm), gm)
            intermediate, mid_cut = inner + sense, cursor
            keep, top, g = keep | pm, top | zm, g*gm
        direct = gain/g if (~keep).sum() == (~top).sum() else 0.
        full = block(inner, p[~keep], residues(p[~keep], z[~top], gain/g), direct)
    else:
        full = inner + block(sensor, p[~keep], weights[~keep], 0.)
    if len(paths) == 2 and current != 'keep':
        sense = block(coil, pc, residues(pc, zc, gc), gc)
    full += sense
    assert cursor == size
    if extra:
        # Add independent reference drives in the modal basis, never in load states.
        taps = 2*np.pi*1e3*np.array(extra[1:])
        a[n:, -1] += taps

    def amp(out, m):
        measured = voltage[:m] if capacitor else np.zeros(m)
        return Amplifier(a[:m, :m].copy(), np.c_[b[:m], a[:m, -1]], np.stack([out[:m], measured]),
                         [[0., out[-1]-beta], [float(not capacitor), 0.]], plant.delay_s)

    normal = amp(full, size)
    if middle is not None:
        stage = amp(intermediate, mid_cut)
    if recovery_khz is not None:
        # Switch the RC rate and readout only in bypass. Keep the same low-pass state.
        pole, zero = recovery_khz
        if (subsets(p)[i].sum() != 1 or subsets(z)[j].sum() != 1 or extra
                or not (0 < pole < np.inf and 0 < zero < np.inf)):
            raise ValueError('expected a first-order lead section and positive frequencies')
        lowpass = np.eye(size+1)[n]
        a[n] = 2*np.pi*1000*pole*(sensor-lowpass)
        reduced = lowpass + (pole/zero)*(sensor-lowpass) + sense
    bypass = amp(reduced, cut)
    # Compare both comparator inputs, including the integrated reference path.
    freq = np.geomspace(20., 4e6, 128)
    expected = model.amplifier(x, plant)
    np.testing.assert_allclose(normal.loop.response(freq), expected.loop.response(freq), rtol=1e-6, atol=1e-12)
    if error:
        def reference(sys):
            mat, = sys._systems
            lhs = 2j*np.pi*freq[:, None, None]*np.eye(len(mat.a)) - mat.a
            return np.sum(np.linalg.solve(lhs, mat.input_b)*mat.c, axis=1) + mat.input_d
        wanted = alpha*reference(expected)-beta
        if extra:
            s = 2j*np.pi*freq[:, None]
            correction = (gain/g)*np.prod(s-z[~top], axis=1)/np.prod(s-p[~keep], axis=1)
            lhs = s[:, :, None]*np.eye(len(taps)) - a[n:, n:-1]
            wanted += np.sum(np.linalg.solve(lhs, taps)*full[n:-1], axis=1) - extra[0]*correction
        np.testing.assert_allclose(reference(normal), wanted, rtol=1e-6, atol=1e-12)
    pair = normal, bypass, a[cut:, cut:-1]
    return pair if middle is None else (*pair, stage)


def evaluate(task):
    family, x, split, index, plant, trials = task
    model = architecture(family)
    normal, bypass, inactive = circuits(plant, model, x, split)
    reduced = bypass.solve(0., options=OPTIONS)
    modes = [p.frequency_hz for p in reduced.points if p.stable]
    row = {'family': family, 'split': ':'.join(map(str, split)), 'plant': index, 'modes': len(modes),
           'fast_hz': max(modes, default=0.), 'removed': len(inactive),
           'unresolved': reduced.unresolved, 'rails': len(reduced.rails)}
    if not trials:
        return row
    points = normal.solve(0., options=OPTIONS)
    target = min(points.points, key=lambda m: abs(m.frequency_hz-500e3))
    assert target.stable and 400e3 <= target.frequency_hz <= 650e3
    return [dict(row, **trial(normal, bypass, inactive, points, target, *args)) for args in trials]


def handover(normal, bypass, inactive, idle, voltage, hold_us, policy, level, width_us=500, preset=None):
    # Switch out the correction 5 us after overload begins, not at the moment of release.
    start = normal.transient(.000505, initial=idle, input_voltage=[(0., 0.), (.0005, level)])
    assert start.status == TransientStatus.OK
    state = start.final_state
    initial = replace(state, x=state.x[:-len(inactive)])
    hold = hold_us*1e-6
    remaining = (width_us-5)*1e-6
    steps = [(0., level), (remaining, voltage)]
    if policy.startswith('sync'):
        window = 80e-6 if policy == 'sync_gated' else 20e-6
        probe = bypass.transient(remaining+hold+window, initial=initial, input_voltage=steps)
        assert probe.status == TransientStatus.OK
        edges = probe.switching_times_s
        if policy in ('sync_rising', 'sync_gated'):
            edges = edges[probe.switching_levels == 1]
            if policy == 'sync_gated':
                edges = qualified_edges(edges, probe.duty, remaining, voltage)
        after = edges[edges >= remaining+hold]
        if not after.size:
            return None
        hold = after[0]+200e-9-remaining
    # At zero hold the returning command belongs to the full loop, not the bypass.
    run = bypass.transient(remaining+hold, initial=initial, input_voltage=steps if hold else level)
    assert run.status == TransientStatus.OK
    disabled = state.x[-len(inactive):]
    if policy.startswith('sync_charge'):
        # Relax to zero during overload, then toward the DC state for the returning command.
        tau = 2e-6 if policy == 'sync_charge2' else 5e-6
        disabled = disabled*np.exp(-(remaining+hold)/tau) + preset*voltage*(1-np.exp(-hold/tau))
    elif policy.endswith('reset'):
        disabled = np.zeros_like(disabled)
    else:
        disabled = np.sum(expm(inactive*(remaining+hold))*disabled, axis=1)
        if policy in ('sync_bleed', 'sync_rising', 'sync_gated'):
            # Add identical 5 us discharge to every disconnected state, including an ideal integrator.
            disabled *= np.exp(-(remaining+hold)/5e-6)
    restart = replace(run.final_state, x=np.r_[run.final_state.x, disabled])
    edges = np.r_[start.switching_times_s-.000505-remaining, run.switching_times_s-remaining]
    return restart, hold, edges


def qualified_edges(rises, duty, release, voltage):
    """Only use completed, post-release cycles available at the rising bridge edge."""
    if len(duty) < 4:
        return rises[:0]
    means = np.lib.stride_tricks.sliding_window_view(2*duty-1, 4)
    ready = (rises[:-4] >= release) & (np.max(abs(means-voltage), axis=1) <= .1) & (np.ptp(means, axis=1) <= .02)
    return rises[4:][ready]


def trial(normal, bypass, inactive, points, target, hold_us, policy, level, width_us=500, late=False,
          driven=None, preset=None):
    idle = target
    if driven is not None:
        target = driven
    voltage = target.state.input_voltage
    case = {'hold_us': hold_us, 'policy': policy, 'level': level, 'width_us': width_us, 'return': voltage}
    result = handover(normal, bypass, inactive, idle, voltage, hold_us, policy, level, width_us, preset)
    if result is None:
        return dict(case, actual_us=np.nan, carrier=False, confirmed_s=np.nan, min_ns=np.nan,
                    end='NO_EDGE', pulse_us=np.nan, after_entry_ns=np.nan)
    restart, hold, edges = result
    result = normal.recovery(target, [voltage], initial=restart, duration=.002-hold)
    assert result.status.item() == TransientStatus.OK
    end = ''
    for horizon in ((.1, .3, .6) if late else (.002,)):
        trace = normal.transient(horizon-hold, initial=restart, input_voltage=voltage, max_events=900_000)
        assert trace.status == TransientStatus.OK
        if late:
            end = points.classify(trace, target_frequency_hz=target.frequency_hz).outcome.name
            if end not in ('UNSETTLED', 'PERIODIC_OTHER'):
                break
    edges = np.r_[edges, trace.switching_times_s+hold]
    remaining = (width_us-5)*1e-6
    edges = edges[edges <= .002]
    pulses = np.diff(edges)
    pulse = pulses.min()
    return {**case, 'actual_us': hold*1e6,
            'carrier': carrier_at_deadline(trace, target.frequency_hz, hold),
            'confirmed_s': hold+result.confirmation_s.item(), 'min_ns': pulse*1e9, 'end': end,
            'pulse_us': edges[pulses.argmin()]*1e6,
            'after_entry_ns': pulses[edges[1:] >= -remaining].min()*1e9}


def shortlist(cases, rows, *, two_poles=False):
    for case in cases:
        family, _, split = case
        group = [r for r in rows if r['family'] == family and r['split'] == ':'.join(map(str, split))]
        assert len(group) == 8
        if not all(not r['unresolved'] and not r['rails'] and 300e3 <= r['fast_hz'] <= 800e3 for r in group):
            continue
        eligible = group[0]['removed'] == 2 if two_poles else all(r['modes'] == 1 for r in group)
        if eligible:
            yield case


# Keep the existing current path and the fastest voltage pole. For the sixth-order
# designs retain the lower real zero; it also captures at short holds.
FINAL = {'broad': ('cascade', 4, 2, 'off'), 'current': ('cascade', 4, 4, 'keep'),
         'ideal': ('cascade', 4, 2, 'off')}


def validate(pool, root):
    for family, x in winners().items():
        trials = [(20, 'sync_reset', level, 500, True) for level in (-2., 2.)]
        tasks = [(family, x, FINAL[family], i, p, trials) for i, p in enumerate(panel()) if p.load_ohm is not None]
        rows = [r for batch in pool.map(evaluate, tasks) for r in batch]
        _csv(root/f'{family}.csv', rows)


def stress(pool, root):
    trials = list(product((20,), ('sync', 'sync_bleed', 'sync_reset'), (-2., -1.1, 1.1, 2.), (20, 50, 2000)))
    loads = tuple(holdout((4., 8.), seed=1436))
    tasks = [(f, x, FINAL[f], i, p, trials) for f, x in winners().items() for i, p in enumerate(loads)]
    _csv(root/'stress.csv', [r for batch in pool.map(evaluate, tasks) for r in batch])


def nonzero(task):
    family, x, i, plant, sensitivity = task
    model = architecture(family)
    normal, bypass, inactive = circuits(plant, model, x, FINAL[family])
    idle = normal.solve(0., options=OPTIONS)
    start = max(idle.points, key=lambda p: p.frequency_hz)
    assert start.stable
    policies = ['sync_bleed']
    preset = None
    if family != 'ideal':
        # Unit capacitor voltage; the current branch is independent and stays connected.
        mat, = normal._systems
        n = len(mat.a) - model.order + 2
        dc = np.linalg.solve(mat.a[n:, n:], -mat.a[n:, 1]/mat.scale[1])*mat.scale[n:]
        preset = dc[-len(inactive):]
        policies.extend(('sync_charge5', 'sync_charge2'))
    rows = []
    for voltage in (.4, .7):
        points = normal.solve(voltage, options=OPTIONS)
        driven = max(points.points, key=lambda p: p.frequency_hz)
        assert driven.stable and driven.frequency_hz > 200e3
        if sensitivity:
            settings = product(('sync_charge2',), (20, 50), (.99, 1., 1.01))
        else:
            settings = product(policies, (20,), (1.,))
        for (policy, hold, gain), level in product(settings, (-2., 2.)):
            row = trial(normal, bypass, inactive, points, start, hold, policy, level, late=not sensitivity,
                        driven=driven, preset=None if preset is None else gain*preset)
            rows.append(dict(family=family, plant=i, gain=gain, **row))
    return rows


def returns(pool, root):
    loads = tuple(holdout((4., 8.), seed=1437))
    tasks = [(f, x, i, p, False) for f, x in winners().items() for i, p in enumerate(loads)]
    _csv(root/'nonzero.csv', [r for batch in pool.map(nonzero, tasks) for r in batch])
    loads = tuple(holdout((4., 8.), seed=1438))
    tasks = [(f, x, i, p, True) for f, x in winners().items() if f != 'ideal' for i, p in enumerate(loads)]
    _csv(root/'sensitivity.csv', [r for batch in pool.map(nonzero, tasks) for r in batch])


def summarize(root):
    fields = ('family', 'split', 'policy', 'hold_us', 'width_us', 'return', 'gain')
    summary = []
    for stage in ('timing', 'two-poles', *FINAL, 'stress', 'nonzero', 'sensitivity'):
        groups = defaultdict(list)
        for row in read(root/f'{stage}.csv'):
            groups[tuple(row.get(k, '') for k in fields)].append(row)
        for key, rows in groups.items():
            late = stage in FINAL or stage == 'nonzero'
            summary.append({'study': stage, **dict(zip(fields, key, strict=True)), 'trials': len(rows),
                            'no_edge': sum(r['end'] == 'NO_EDGE' for r in rows),
                            'carrier': sum(r['carrier'] == 'True' for r in rows),
                            'confirmed': sum(float(r['confirmed_s']) <= .002 for r in rows),
                            'target': sum(r['end'] == 'TARGET' for r in rows) if late else ''})
    _csv(root/'summary.csv', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', dest='directory', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    root = args.directory
    run_directory(root, 'decomposition', {})
    plants = panel()
    cases = [(f, x, s) for f, x in winners().items() for s in splits(factors(architecture(f), x))]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(evaluate, [(*c, i, p, None) for c in cases for i, p in enumerate(plants[:8])]))
        _csv(root/'screen.csv', rows)
        trials = list(product((5, 20, 100), ('decay', 'reset', 'sync', 'sync_reset'), (-2., 2.)))
        for name in ('timing', 'two-poles'):
            selected = shortlist(cases, rows, two_poles=name == 'two-poles')
            tasks = [(*c, i, p, trials) for c in selected for i, p in enumerate(plants[:8])]
            _csv(root/f'{name}.csv', [r for batch in pool.map(evaluate, tasks) for r in batch])
        validate(pool, root)
        stress(pool, root)
        returns(pool, root)
    summarize(root)
