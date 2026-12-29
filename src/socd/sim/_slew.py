"""Slow modulation of a centered PWM pulse, through third order in audio rate."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import get_num_threads, njit
from scipy.interpolate import CubicSpline


@njit(inline='always')
def _product(row, s, out):
    # Taylor coefficients of a factored polynomial at s, including zeros on a carrier line.
    out[:] = 0
    out[0] = row[-1]
    for root in row[:-1]:
        if not np.isfinite(root):
            break
        for j in range(6, 0, -1):
            out[j] = (s-root)*out[j] + out[j-1]
        out[0] *= s-root


@njit(cache=True, error_model='numpy', nogil=True)
def _moments(num, den, delay, frequencies, weights, u, v, start, stop):
    # U[j,k] = edge projection of H^(j)(inω)/j! * (in)^k * A_n.
    # V uses dA_n/dm. Real part = edge mean, imaginary part = half difference.
    a, b, g = (np.empty(7, np.complex128), np.empty(7, np.complex128), np.empty(7, np.complex128))
    for i in range(start, stop):
        direct = num[i,-1].real if np.isfinite(num[i]).sum() == np.isfinite(den[i]).sum() else 0.
        lag = np.ones(7)
        for k in range(1, 7):
            lag[k] = lag[k-1]*(-delay[i]/k)
        for h in range(weights.shape[0]):
            for n in range(1, weights.shape[1]+1):
                s = 2j*np.pi*frequencies[i,h]*n
                _product(num[i], s, a)
                _product(den[i], s, b)
                if b[0] == 0:
                    u[i, h, 1, 1] = np.nan
                    break
                # Divide the Taylor series before applying transport delay. The direct
                # term contributes no nonlinear products away from a coincident jump.
                for j in range(7):
                    for k in range(1, j+1):
                        a[j] -= b[k]*a[j-k]
                    a[j] /= b[0]
                a[0] -= direct
                phase = np.exp(-delay[i]*s)
                for j in range(7):
                    g[j] = a[j]
                    for k in range(1, j+1):
                        g[j] += lag[k]*a[j-k]
                    g[j] *= phase
                # Only four diagonals of each moment table enter the expansion.
                ur, ui, vr, vi = weights[h,n-1]
                factor = 1. + 0j
                for k in range(4):
                    for j in range(k, k+4):
                        z = g[j]*factor
                        if k > 0:
                            u[i,h,j,k] += complex(ur*z.real, ui*z.imag)
                        if k < 3:
                            v[i,h,j,k] += complex(vr*z.real, vi*z.imag)
                    factor *= 1j*n


def _grid(num, den, delay, duties, frequencies, count):
    """One shared grid. Columns multiply m', m'', m'², m''', m'm'', m'³ (SI)."""
    # Complementing the duty negates the pulse amplitude's mean projection,
    # but preserves the edge difference. Its derivative has opposite parity.
    half = len(duties)//2 if np.allclose(duties + duties[::-1], 1., rtol=0., atol=1e-15) else 0
    n = np.arange(1, count)
    angle = np.pi*n*duties[half:, None]
    sn, cs = np.sin(angle), np.cos(angle)
    t = np.minimum(1., 2 - 2*n/count)
    taper = t**3*(10 - 15*t + 6*t*t)
    amp, deriv = 4*sn*taper/(np.pi*n), 2*cs*taper
    weights = np.stack((amp*cs, amp*sn, deriv*cs, deriv*sn), axis=-1)
    u = np.zeros((len(num), len(sn), 7, 4), np.complex128)
    v = np.zeros_like(u)
    args = num, den, delay, frequencies[:, half:], weights, u, v
    # Release the GIL over disjoint rows, without entering Numba's non-reentrant workqueue.
    workers = min(8, get_num_threads(), max(1, len(num)//16))
    if workers == 1:
        _moments(*args, 0, len(num))
    else:
        with ThreadPoolExecutor(workers) as pool:
            jobs = [pool.submit(_moments, *args, i*len(num)//workers, (i+1)*len(num)//workers)
                    for i in range(workers)]
            for job in jobs:
                job.result()
    u, v = u.transpose(2, 3, 0, 1), v.transpose(2, 3, 0, 1)
    if half:
        u = np.concatenate((-u[..., -half:][..., ::-1].conj(), u), axis=-1)
        v = np.concatenate((v[..., -half:][..., ::-1].conj(), v), axis=-1)
    sensitivity = u[1,1]

    def project(term):
        # Shift the instantaneous carrier until both comparator edges agree.
        shift = -term.imag / sensitivity.imag
        return shift, term.real + sensitivity.real*shift

    def derivative(x, order=1):
        finite = np.isfinite(x).all(axis=1)
        return CubicSpline(m, np.where(finite[:, None], x, 0.), axis=1)(m, order)

    m = 2*duties - 1
    # a = dω/dm; l, b, c are frequency corrections for m', m'', m'².
    a = -2*v[0,0].imag / sensitivity.imag
    l, k1 = project(v[1,0] + a*u[2,1])
    da, dl = derivative(a), derivative(l)
    q = (np.pi/2)**2
    b, k2 = project(v[2,0] + l*u[2,1] + a*u[3,1])
    c, k3 = project((q+l*l)*u[2,2] + dl*u[2,1] + 2*l*v[2,1]
                    + 3*a*v[3,1] + da*u[3,1] + 3*l*a*u[3,2] + 3*a*a*u[4,2])
    # Collect third-order terms of the delayed pulse envelope (see docs/distortion.md).
    _, k4 = project(b*u[2,1] + v[3,0] + l*u[3,1] + a*u[4,1])
    _, k5 = project((derivative(b)+2*c)*u[2,1] + 2*b*(l*u[2,2]+v[2,1])
                    + 3*((q+l*l+b*a)*u[3,2] + 2*l*v[3,1] + dl*u[3,1])
                    + 10*a*(v[4,1]+l*u[4,2]) + 3*da*u[4,1] + 10*a*a*u[5,2])
    _, k6 = project(derivative(c)*u[2,1] + 2*c*(l*u[2,2]+v[2,1])
                    + (q+3*l*l)*v[3,2] + 3*dl*v[3,1] + derivative(l,2)*u[3,1]
                    + l*(3*q+l*l)*u[3,3] + 3*(l*dl+c*a)*u[3,2]
                    + 6*a*(q+l*l)*u[4,3] + 4*da*v[4,1] + derivative(a,2)*u[4,1]
                    + (6*a*dl+4*l*da)*u[4,2] + 12*l*a*v[4,2]
                    + 15*a*a*(v[5,2]+l*u[5,3]) + 10*a*da*u[5,2] + 15*a**3*u[6,3])
    # Restore the linear -D*m(t-delay) term removed from the carrier sums.
    direct = np.where(np.isfinite(num).sum(1) == np.isfinite(den).sum(1), num[:, -1].real, 0.)
    k1 += (direct*delay)[:, None]
    k2 -= (direct*delay**2/2)[:, None]
    k4 += (direct*delay**3/6)[:, None]
    return np.stack((k1, k2, k3, k4, k5, k6), axis=-1)


def coefficients(result, count=64):
    duties = np.atleast_2d(result.sweep.duties)
    frequencies = np.atleast_2d(result.sweep.frequency_hz)
    out = np.full((*duties.shape, 6), np.nan)
    groups = {}
    for i in np.flatnonzero(result.converged):
        groups.setdefault(duties[i].tobytes(), []).append(i)
    for rows in groups.values():
        h = duties[rows[0]]
        h = h[np.isfinite(h)]
        if len(h) < 4:
            continue
        for start in range(0, len(rows), 128):
            sel = rows[start:start+128]
            params = [arr[sel] for arr in result._feedback]
            with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
                out[sel, :len(h)] = _grid(*params, h, frequencies[sel, :len(h)], count)
    return out
