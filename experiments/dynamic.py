"""Compare quasi-static and slow-modulation estimates on saved switching measurements."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicHermiteSpline, CubicSpline
from scipy.stats import spearmanr

from socd.opt import DEFAULT_OPTIONS

from .convergence import study
from .stimuli import TONES, measure

DATA = Path(__file__).with_name('data') / 'tones.npz'


def slew(loop, m, frequency, harmonics=64):
    """Coefficient of dm/dt in the two-edge condition; t in microseconds.

    For the voltage-only study (stable, relative degree two). The taper damps
    the tail of the differentiated Fourier series, not the audio waveform.
    """
    n = np.arange(1, harmonics+1)[None, None, :]
    beta = np.pi/2 * (1 + m[None, :, None]) * n
    sin, cos = np.sin(beta), np.cos(beta)
    a, da = 4*sin/(np.pi*n), 2*cos
    s = 2j*np.pi*1e-6 * frequency[:, :, None] * n
    # H, H' and H'' via the logarithmic derivatives of the delayed ZPK product.
    delay = np.atleast_1d(loop.delay)[:, None, None] * 1e6
    assert loop.poles.shape[1] - loop.zeros.shape[1] == 2
    h = np.exp(-s*delay) * loop.gain[:, None, None] * 1e-12
    first, second = np.zeros_like(s) - delay, np.zeros_like(s)
    for roots, sign in ((loop.zeros, 1), (loop.poles, -1)):
        for root in roots.T:
            delta = s - root[:, None, None]*1e-6
            h = h * delta if sign == 1 else h / delta
            inv = sign / delta
            first += inv
            second -= sign * inv**2
    dh = h * first
    ddh = h * (first**2 + second)
    t = np.clip(2 - 2*n/harmonics, 0., 1.)
    taper = t**3 * (10 - 15*t + 6*t*t)

    def difference(y):
        return np.sum(taper * sin * y.imag, axis=-1, keepdims=True)

    # Implicit derivative of the frozen switching frequency, then the
    # frequency shift needed to keep rising and falling thresholds equal.
    sensitivity = 1j*n*a*dh
    slope = difference(sensitivity)
    omega_m = -2*difference(da*h) / slope
    moving = dh*da + .5j*n*ddh*a*omega_m
    balanced = moving - sensitivity * (difference(moving) / slope)
    return np.sum(taper * cos * balanced.real, axis=-1)


def predict(problem, points, harmonics=64):
    """Compare corrections on identical scans. Output axes: candidate, method, stimulus."""
    loop = problem.space.decode(points)
    result = loop.characterize((.05, .95), include_duties=(.1, .9), mode='screen',
                               target_frequency_hz=500e3, options=DEFAULT_OPTIONS, include_branches=False)
    assert result.converged.all()
    sw = result.sweep
    m = 2*sw.duties[0] - 1
    assert np.all(sw.duties == sw.duties[0])
    curve = CubicHermiteSpline(m, sw.dc_input, 1/sw.dc_gain, axis=1)
    k = curve(0., 1)[:, None]
    # K is even by bridge polarity symmetry. Keep two knots beyond the peak.
    use = (m >= 0) & (m <= .65)
    coeff = slew(loop, m[use], sw.frequency_hz[:, use], harmonics)
    dynamic = CubicSpline(m[use], coeff, axis=1, bc_type=((1, np.zeros(len(points))), 'not-a-knot'))
    t = 2*np.pi*np.arange(1024)/1024
    out = []
    for base, tones, bins in [(1000, [1], [2, 3, 4, 5]), (6000, [1], [2, 3]), (1000, [19, 20], [1, 18, 21])]:
        phase = t[:, None] * tones
        feedback = loop.response(base*np.array(bins))
        rotate = np.exp(1j*np.outer(bins, t))

        def products(signal, bins=bins):
            return np.fft.rfft(signal, axis=1)[:, bins] * (2/len(t))

        for amp in ((.25, .5) if len(tones) == 1 else (.15, .2)):
            wave = amp*np.sin(phase).sum(axis=1)
            speed = amp*2*np.pi*base*1e-6 * (np.cos(phase)*tones).sum(axis=1)
            dc = curve(wave)
            residual = products(dc - k*wave)
            effective = (dc*wave).sum(axis=1, keepdims=True) / np.sum(wave**2)
            original = -residual/(feedback + k)
            shifted = -residual/(feedback + effective)
            delta = np.einsum('ij,jk->ik', original, rotate).real
            correction = original - products((curve(wave, 1) - k)*delta)/(feedback + k)
            moving = original - products(dynamic(abs(wave))*speed)/(feedback + k)
            peaks = np.stack((original, shifted, correction, moving), axis=1)
            offset = 110 if len(tones) == 1 else 115
            out.append(20*np.log10(np.linalg.norm(peaks, axis=2)/(np.sqrt(len(tones))*amp)) + offset)
    # Evaluate the library estimator on exactly the same rows, tones and scan.
    opts = {"bandwidth_hz": 22e3}
    third = [result.estimate_distortion(f, a, **opts).thd_db + 110 for f, a in problem.measurements.thd]
    third.extend(result.estimate_imd((19e3, 20e3), (a, a), **opts).imd_db + 115
                 for a in problem.measurements.imd_levels)
    return np.concatenate((np.stack(out, axis=-1), np.stack(third, axis=-1)[:, None]), axis=1)


def report(labels, scores, truth):
    rows = defaultdict(list)
    for i, key in enumerate(labels):
        rows[key].append(i)
    names = ('static', 'gain', 'iteration', 'first', 'third', 'two-cycle')
    for name, estimate in zip(names, scores.T, strict=True):
        rho, loss = [], []
        for indices in rows.values():
            y, x = truth[indices], estimate[indices]
            rho.append(spearmanr(x, y).statistic)
            loss.append(y[x.argmin()] - y.min())
        error = abs(truth - estimate)
        print(f'{name:10} rho {np.median(rho):.3f}  abs p50/p95/max {np.quantile(error, [.5,.95,1]).round(4)}'
              f'  regret mean/max {np.mean(loss):.4f}/{max(loss):.4f} dB  within 1 dB {sum(v<=1 for v in loss)}'
              f'  pass changes {np.sum((estimate<=0) != (truth<=0))}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--remeasure', action='store_true', help='repeat all nine saved measurements per design')
    mode.add_argument('--check-windows', action='store_true', help='compare automatic periods with 16 periods')
    parser.add_argument('--harmonics', type=int, default=64, help='carrier terms for the first-order experiment')
    args = parser.parse_args()
    if args.harmonics < 2:
        parser.error('at least two carrier terms required')
    with np.load(DATA) as data:
        groups, coords, db = data['group'], data['points'], data['db']
    # 'holdout' and 'late' are disjoint subsets of the same searches.
    for sample in ('late', 'holdout', 'pilot'):
        for order in (3, 6, 10):
            mask = np.char.startswith(groups, f'{sample}-{order}-')
            p = study(order)
            x = coords[mask, :p.space.dimension]
            actual = db[mask]
            if args.remeasure or args.check_windows:
                plan = ([(tone, None) for tone in TONES] if args.check_windows else
                        [(tone, 2) for tone in TONES[1::2]] + [(tone, 16) for tone in TONES])
                measured = []
                for point in x:
                    row = measure((order, point, False), plan=plan)
                    assert row["status"] == "ok"
                    measured.append([row[f'{tone}_{cycles}'] for tone, cycles in plan])
                measured = np.array(measured)
                if args.check_windows:
                    labels = groups[mask]
                    a, b = measured.max(axis=1), actual[:, 3:].max(axis=1)
                    rows = [np.flatnonzero(labels == label) for label in np.unique(labels)]
                    loss = max(b[i][a[i].argmin()] - b[i].min() for i in rows)
                    changed = sum(not np.array_equal(a[i].argsort(), b[i].argsort()) for i in rows)
                    print(sample, order, len(x), 'worst-score p50/p95/max', np.quantile(abs(a-b), [.5, .95, 1]),
                          'max stimulus error', np.max(abs(measured-actual[:, 3:])),
                          'pass changes', np.count_nonzero((a <= 0) != (b <= 0)),
                          'rank changes', changed, 'of', len(rows), 'groups, max regret', loss)
                    continue
                np.testing.assert_allclose(measured, actual, atol=.01)
                actual = measured
            print(sample, order, len(x))
            predictions = np.vstack([predict(p, batch, args.harmonics) for batch in np.array_split(x, (len(x)+127)//128)])
            report(groups[mask], np.column_stack([predictions.max(axis=2), actual[:, :3].max(axis=1)]),
                   actual[:, 3:].max(axis=1))


if __name__ == '__main__':
    main()
