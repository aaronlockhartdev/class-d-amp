"""Finite-bandwidth active-RC error channels, with optional two-stage returns."""
import numpy as np
from numba import njit

from socd.sim import Amplifier
from socd.sim._backends.cpu.dynamics import _edges

from .conditioning import multi_delay
from .generation import evaluate, modes, residual, root

GBW = 40e6
# L: series RC from minus to reference, F: parallel RC feedback, R: resistive.
# B is an F with an extra resistor from the following F output to minus.


def components(forms, u):
    """Return LC and (feedback R, leg R, C, return conductance) per stage."""
    if not forms or set(forms)-set('LFBHR') or 'B' in forms.replace('BF', ''):
        raise ValueError('unknown stage or B without its following F')
    omega = 2*np.pi*(29e3+14e3*u[:, 0])
    z = 2.5+5*u[:, 1]
    stages = []
    for form, (g, f, tap) in zip(forms, u[:, 2:].T.reshape(-1, 3, len(u)), strict=True):
        ratio = 10**(-1.2+3.2*g)
        rg = 1e4/np.sqrt(ratio)
        rf = rg*ratio
        if form == 'L':
            cap = 1/(2*np.pi*rg*10**(5.3+1.6*f))
        elif form == 'H':
            cap = 1/(2*np.pi*rf*10**(5+1.4*f))
        elif form == 'R':
            cap = np.zeros_like(f)
        else:
            cap = 1/(2*np.pi*rf*10**(2.5+2.5*f))
        stages.append((rf, rg, cap, 10**(-6+2*tap) if form == 'B' else np.zeros_like(f)))
    return z/omega, 1/(omega*z), stages


def compile_rc(forms, u, load, shunt=False):
    """Rows: inductor current, terminal, then op amp output and capacitor voltage."""
    inductance, capacitance, parts = components(forms, u)
    n = 2+2*len(forms)-forms.count('R')
    # Two final columns are bridge and reference, never differentiated.
    a = np.zeros((len(u), n, n+2))
    basis = np.eye(n+2)
    current, terminal, bridge, ref = basis[[0, 1, -2, -1]]
    a[:, 0] = (bridge-terminal-.03*current)/inductance[:, None]
    a[:, 1] = (current-terminal/load)/capacitance[:, None]
    prev = terminal
    k = 2
    for form, part in zip(forms, parts, strict=True):
        rf, rg, cap, tap = (v[:, None] for v in part)
        gf = 1/rf + (.001 if shunt and form in 'FB' else 0.)
        y, x = basis[k:k+2]
        if form in 'FBH':
            minus = y+x
            a[:, k+1] = -gf*x + (ref-minus)/rg
            if form == 'B':
                a[:, k+1] += tap*(basis[k+2]-minus)
            a[:, k+1] /= cap
        else:
            lo = ref+x if form == 'L' else ref
            minus = (gf*y+lo/rg)/(gf+1/rg)
            if form == 'L':
                a[:, k+1] = (minus-lo)/(rg*cap)
        a[:, k] = 2*np.pi*GBW*(prev-minus-y/1e5)
        prev = y
        k += 1+(form != 'R')
    return a[:, :, :n], a[:, :, n:], np.stack([prev-ref, terminal])


def amplifier(forms, x, delay, load, shunt=False, bridge=False, trim=None):
    a, b, c = compile_rc(forms, x[None], load, shunt)
    if trim is not None:
        # Fixed 10 kohm divider before the first high-impedance plus input.
        _, cap, _ = components(forms, x[None])
        a[0, 1, 1] -= 1/(1e4*cap[0])
        a[0, 2, 1] *= trim
    if bridge:
        c[1] = 0
        c[1, -2] = 1
    return Amplifier(a[0], b[0], c[:, :-2], c[:, -2:], delay)


def screen(forms, u, shunt=False, delay=None):
    def build(load, keep, protect=False):
        a, b, c = compile_rc(forms, u[keep], load, protect)
        return a, b[:, :, 0], np.broadcast_to(c[:, :-2], (len(a), 2, a.shape[1]))

    if delay is None:
        delay = multi_delay(build, .05)
    _, _, rho, ok, hz = evaluate(build, 0, u[:, 0], delay)
    if shunt and ok.any():
        _, _, other, valid, _ = evaluate(lambda load, keep: build(load, keep, True),
                                         0, u[:, 0], np.where(ok, delay, np.nan))
        ok &= valid
        rho = np.maximum(rho, other)
    return delay, rho, ok, hz


def signature(forms, u, load=4.):
    """Bridge-to-error response at audio, LC and carrier frequencies."""
    l, c, parts = components(forms, u)
    s = 2j*np.pi*np.array([1e3, 6e3, 18e3, 40e3, 100e3, 550e3])[:, None]
    response = 1/(1+(.03+s*l)*(1/load+s*c))
    inv = 1e-5+s/(2*np.pi*GBW)
    following = 1.
    for form, (rf, rg, cap, tap) in zip(reversed(forms), reversed(parts), strict=True):
        gf = 1/rf + (s*cap if form in 'FBH' else 0.)
        gg = s*cap/(1+s*cap*rg) if form == 'L' else 1/rg
        following = 1/(inv+(gf+tap*following)/(gf+gg+tap))
        response *= following
    return response.T


@njit(cache=True)
def curvature(p, c, frequency, delay, peak):
    # Project the nonlinear DC edge error onto the third harmonic. Follow the
    # idle branch outwards; a missing bracket is not a low distortion score.
    product = 0.
    for i in range(8):
        angle = (i+.5)*np.pi/16
        m = -peak*np.sin(angle)
        duty = (m+1)/2
        low, high = .55*frequency, 1.15*frequency
        left = residual(p, c, duty, low, delay)
        if left*residual(p, c, duty, high, delay) > 0:
            return np.nan
        frequency = root(p, c, duty, delay, low, high, left)
        up, down = _edges(p, duty, 1/frequency, delay)
        error = np.sum(c*(.5*(up+down)-m)).real
        product += error*np.sin(3*angle)
    return product/(4*peak)


def predict(forms, u, delay, hz):
    response = signature(forms, u)
    a, b, c = compile_rc(forms, u, 4.)
    p, weights, _ = modes((a, b[:, :, 0], np.broadcast_to(c[:, :-2], (len(a), 2, a.shape[1]))))
    out = []
    for peak in (.5, .84):
        err = np.array([curvature(p[i], weights[i], hz[i], delay[i], peak) for i in range(len(a))])
        out.append(20*np.log10(1e-12+abs(err/response[:, 2])))
    return np.maximum(*out), response
