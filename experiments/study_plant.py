"""Shared physical plant for the fixed-priority synthesis study. SI units."""
from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import expm

from socd.sim import Amplifier

from .active_rc import GBW, components
from .carrier import limited
from .paired import BAND, TARGET, delays
from .priorities import DEVICE, evaluate, stimulus


@dataclass(frozen=True)
class Corner:
    ohms: float
    henry: float = 0.
    scale: float = 1.
    lot: int = 0

def fraction(weight, first, second):
    """Voltage fraction of a split conductance, including resistor mismatch."""
    return weight*second/(weight*second+(1-weight)*first)


def matrices(forms, arch, x, corner, recovery, trim=1.):
    """Inductor, terminal, (output, C) pairs, damper, lead strays, load current, mux.

    All switch paths have the same pad capacitance in both positions. Roff is
    the effective leakage of an open branch, including its series resistor.
    """
    if arch in ('net:parts', 'net:loaded'):
        from .parts_plant import compile_net
        return compile_net(len(forms), x, corner, recovery, trim, loaded=arch == 'net:loaded')
    graph = arch.startswith('net:')
    mesh = arch.startswith('net:mesh:')
    arch = arch.removeprefix('net:').removeprefix('mesh:') if graph else arch
    if arch not in ('nested', 'switch', 'same', 'independent') or set(forms)-set('LF'):
        raise ValueError('unknown configuration')
    n = len(forms)
    end = 2+3*n if graph else -5
    ind, cap, stages = components(forms, x[:, :end])
    slots = 0
    if mesh:
        feeds = x[:, end:end+3*n].reshape(len(x), n, 3)
        edges = x[:, end+3*n:-5].reshape(len(x), -1, 4)
        slots = edges.shape[1]
    elif graph:
        wires = x[:, end:-5].reshape(len(x), n, 7)
        slots = n
    rd, cd, _ = limited(x[:, -5:-3], False)
    # Same lot for both switch positions, independent of the candidate's values.
    rng = np.random.default_rng(corner.lot)

    def tol(span):
        return rng.uniform(1-span, 1+span) if corner.lot else 1.

    ind, cap, rd, cd = ind*tol(.05), cap*tol(.05), rd*tol(.01), cd*tol(.05)
    ron, goff, stray = 5*tol(.2), 1e-8, 2e-12*tol(.2)
    mux_cap = 4e-12*tol(.2)
    damper = 2+2*n
    lead = damper+1
    extra = lead+forms.count('L')
    size = extra+slots+bool(corner.henry)+1
    a = np.zeros((len(x), size, size+2))
    eye = np.eye(size+2)
    current, out, bridge, ref = eye[[0, 1, -2, -1]]
    a[:, 0] = (bridge-out-.03*current)/ind[:, None]
    if corner.henry:
        load = eye[size-2]
        a[:, size-2] = (out-corner.ohms*load)/corner.henry
    else:
        load = out/corner.ohms
    a[:, 1] = (current-load-out/1e4-(out-eye[damper])/rd[:, None])/cap[:, None]
    a[:, damper] = (out-eye[damper])/(rd*cd)[:, None]
    # For net: circuits trim is the external source gain, not a sense divider.
    if graph:
        ref = ref*trim
        taps = np.stack([0*out, *eye[2:2*n+1:2], out, current, bridge, ref])
    if mesh:
        # Signed destinations: +j to plus, -j to minus (one based), 0 off.
        source, dest, resistance, coupling = edges.transpose(2, 0, 1)
        rows = np.arange(len(x))[:, None]
        pin = np.where(dest < 0, n-dest-1, dest-1).astype(int)
        g = (dest != 0)/10**(3.3+2.4*resistance)
        cc = 10**(-12+4*coupling)
        states = eye[extra:extra+slots]
        ac = (dest != 0) & (coupling > 0)
        nodes = taps[source.astype(int)]-ac[..., None]*states
        injections = np.zeros((len(x), 2*n, size+2))
        pins = np.empty_like(injections)
        conductance = np.zeros((len(x), 2*n))
        # Separate stream keeps base-part tolerance draws paired across cuts.
        if corner.lot:
            parts = np.random.default_rng([corner.lot, 22])
            g /= parts.uniform(.99, 1.01, slots)
            cc *= parts.uniform(.95, 1.05, slots)
        np.add.at(conductance, (rows, pin), g)
        np.add.at(injections, (rows, pin), g[..., None]*nodes)
    prev = out if graph else trim*out
    for j, (form, (rf, rg, c, _)) in enumerate(zip(forms, stages, strict=True)):
        k = 2+2*j
        y, stored = eye[k:k+2]
        rf, rg, c = rf*tol(.01), rg*tol(.01), c*tol(.05)
        alt = tol(.01)
        if arch == 'independent' and j == n-1:
            prev = trim*out
        change = recovery and arch in ('switch', 'same')
        if not j:
            # First Rf is selected by SPDT. Others keep Rf and switch a shunt.
            resistor = rf*10**(1.5*x[:, -2]-1)*alt if change else rf
            gf = 1/(resistor+ron)+goff
        else:
            shunt = 10**(1.7+2*x[:, -1])*alt
            gf = 1/rf+(1/(shunt+ron) if change else goff)
        minus = y+(eye[lead] if form == 'L' else stored)
        drive, cross = ref, 0.
        if mesh:
            main, alpha, restore = feeds[:, j].T
            if recovery:
                alpha = np.where(restore > .5, 1., alpha)
            drive = fraction(alpha, tol(.01), tol(.01))[:, None]*ref
            # KCL at the high-impedance plus pin, fed through 10 kΩ.
            gp = 1/(1e4*tol(.01))
            plus = (gp*taps[main.astype(int)]+injections[:, j])/(gp+conductance[:, j, None])
            cross = injections[:, n+j]-conductance[:, n+j, None]*minus
            pins[:, j], pins[:, n+j] = plus, minus
            prev = plus
        elif graph:
            source, resistance, coupling, bypass, mix, alpha, restore = wires[:, j].T
            # All source taps are low-Z copies. A 1 ohm transimpedance is
            # assumed for current; sense buffers are ideal in this pilot.
            if recovery:
                alpha = np.where(restore > .5, 1., alpha)
            alpha = fraction(alpha, tol(.01), tol(.01))
            drive = alpha[:, None]*ref
            src = source.astype(int)
            node = taps[src]
            node = np.where((src == n+4)[:, None], drive, node)
            # One optional resistor or series RC into each minus input.
            # Unused capacitor slots decay independently (never switched).
            state = eye[extra+j]
            r = 10**(3.3+2.4*resistance)*tol(.01)
            cc = 10**(-12+4*coupling)*tol(.05)
            ac = (src > 0) & (coupling > 0)
            drop = node-minus
            cross = ((src > 0)[:, None]*drop-ac[:, None]*state)/r[:, None]
            a[:, extra+j] = np.where(ac[:, None], cross/cc[:, None], -(j+1)*1.7e6*state)
            weight = fraction(mix, tol(.01), tol(.01))[:, None]
            prev = (1-weight)*prev+weight*taps[bypass.astype(int)]
        if form == 'L':
            leg = (minus-drive-stored)/rg[:, None]
            a[:, k+1] = leg/c[:, None]
            a[:, lead] = (cross-leg-gf[:, None]*eye[lead])/stray
            lead += 1
        else:
            a[:, k+1] = (cross+(drive-minus)/rg[:, None]-gf[:, None]*stored)/(c+stray)[:, None]
        a[:, k] = 2*np.pi*GBW*(prev-minus-y/1e5)
        prev = y
    if mesh:
        currents = g[..., None]*(nodes-pins[rows, pin])
        a[:, extra:extra+slots] = np.where(ac[..., None], currents/cc[..., None],
                                           -1.7e6*np.arange(1, slots+1)[:, None]*states)
    # Both throws feed one capacitive comparator input through isolation resistors.
    nominal = 2*n-2 if arch == 'independent' else 2*n
    safe = 2 if arch in ('nested', 'switch') else 2*n
    on, off = (safe, nominal) if recovery else (nominal, safe)
    mux = eye[size-1]
    a[:, -1] = ((eye[on]-mux)/(330+ron)+goff*(eye[off]-mux))/mux_cap
    if graph:
        # Store mux voltage in source units: the comparator always subtracts
        # the unscaled external command, including in the nonlinear replay.
        a[:, -1, :-3] /= trim
    obs = np.stack((mux-eye[-1], out))
    return a[:, :, :size], a[:, :, size:], obs


def bridge_output(idle, forms, arch, x, corner, trim):
    """Observe the bridge rather than the terminal, preserving the calibrated idle loop."""
    a, b, c = matrices(forms, arch, x[None], corner, False, trim)
    c[1] = 0.
    c[1, -2] = 1.
    return replace(idle, amp=Amplifier(a[0], b[0], c[:, :-2], c[:, -2:], idle.amp.loop.delay))


def model(forms, arch, x, corner, recovery, trim=1.):
    a, b, c = matrices(forms, arch, x[None], corner, recovery, trim)
    return Amplifier(a[0], b[0], c[:, :-2], c[:, -2:], delays(x)*corner.scale)


def system(forms, arch, x, corner, trim, ns):
    delay = delays(x)*corner.scale
    ticks = round(delay*1e9/ns)
    dt = delay/ticks
    nominal = model(forms, arch, x, corner, False, trim)
    points = nominal.solve(0.).points
    p = min((p for p in points if p.stable and BAND[0] <= p.frequency_hz <= BAND[1]),
            key=lambda p: abs(p.frequency_hz-(500e3 if arch.startswith('net:') else TARGET)))
    if p.state.bridge != -1 or len(p.state.pending_s) != 1 or not np.allclose(p.state.pending_s, [delay], atol=1e-12):
        raise ArithmeticError('initial decision')
    maps = []
    for state in (False, True):
        a, b, _ = matrices(forms, arch, x[None], corner, state, trim)
        matrix = np.pad(np.column_stack((a[0], b[0])), ((0, 2), (0, 0)))
        maps.append(expm(matrix*dt)[:-2])
    return np.array(maps), p.state.x, ticks, dt*1e6


def trials(plant, corner, patterns, policy, channels, device=DEVICE, *, dead_us=0., wired=False, strict=False):
    cases = [(kind, level, corner.ohms, corner.scale, stimulus(plant, kind, level, *rest))
             for kind, level, *rest in patterns]
    return evaluate(cases, policy, device, channels=channels, comparator=-1, dead_us=dead_us, wired=wired,
                    strict=strict)
