"""Charge-coordinate nodal solver for the component-graph pilot (SI units)."""
import numpy as np

from .active_rc import GBW
from .carrier import limited

# Positive node numbers: comparator +/-, detector +/-, junctions, then amp +/- pairs.
# Nonpositive: ground, terminal, command, current sense, switch node, amp outputs.
PINS = 9
R, C, RUN, SAFE = 1, 2, 3, 4


def links(x):
    return x[..., 2:-5].reshape(*x.shape[:-1], -1, 4)


def compile_net(n, x, corner, recovery, trim=1., *, loaded=False, losses=None):
    """Each row is (node, node, kind, log10 SI value). Switches are series R.

    For passive nodes v and stiff sources s, charge q = M v - D s. Store
    z = inv(M) q, so steps of the command or bridge need no differentiation.
    Both configurations share M and D, including open switch capacitance.
    """
    count, pins = len(x), PINS+2*n
    # Keep amplifier outputs at the same indices as the shared nonlinear replay.
    outputs = np.arange(2, 2+2*n, 2)
    idx = np.r_[np.arange(2+3*n, 2+3*n+PINS), np.column_stack((outputs+1, 2+2*n+np.arange(n))).ravel()]
    damper = 2+n+pins
    size = damper+3+bool(corner.henry)+loaded
    eye = np.eye(size+2)
    a = np.zeros((count, size, size+2))
    current, out, bridge, ref = eye[[0, 1, -2, -1]]
    sources = np.stack([out*0, out, trim*ref, current, bridge, *eye[outputs]])
    rng = np.random.default_rng(corner.lot)

    def tol(span, shape=None):
        return rng.uniform(1-span, 1+span, shape) if corner.lot else 1.

    w, z = 2*np.pi*(29e3+14e3*x[:, 0]), 2.5+5*x[:, 1]
    ind, cap = z/w*tol(.05), tol(.05)/(z*w)
    if loaded:
        # Current sensing is optional: 10 mΩ shunt + gain 100, 10 MHz pole.
        shunt = .01*np.any(links(x)[:, :, :2] == -3, axis=(1, 2))
        sources[3] = eye[-5]
        a[:, -3] = 2*np.pi*10e6*(current-eye[-5])
        a[:, 0] = (bridge-out-(.03+shunt[:, None])*current)/ind[:, None]
    else:
        rd, cd, _ = limited(x[:, -5:-3], False)
        rd, cd = rd*tol(.01), cd*tol(.05)
        a[:, 0] = (bridge-out-.03*current)/ind[:, None]
    if corner.henry:
        load = eye[damper+1]
        a[:, damper+1] = (out-corner.ohms*load)/corner.henry
    else:
        load = out/corner.ohms
    if not loaded:
        a[:, 1] = (current-load-out/1e4-(out-eye[damper])/rd[:, None])/cap[:, None]
        a[:, damper] = (out-eye[damper])/(rd*cd)[:, None]

    left, right, kind, value = links(x).transpose(2, 0, 1)
    if (not np.isfinite(x).all() or np.any(x[:, -1] != n)
            or np.any((kind < 0) | (kind > SAFE) | (kind != np.floor(kind)))
            or any(np.any((p < -4-n) | (p > pins) | (p != np.floor(p))) for p in (left, right))):
        raise ValueError('invalid component or pin')
    switched = (kind == RUN) | (kind == SAFE)
    on = kind == (SAFE if recovery else RUN)
    resistor = 10**value*tol(.01, value.shape)
    g = (kind == R)/resistor+on/(resistor+5*tol(.2, value.shape))+(switched & ~on)*1e-8
    c = (kind == C)*10**value*tol(.05, value.shape)+switched*1e-12*tol(.2, value.shape)
    # Incidence from passive nodes to passive nodes or buffered sources.
    nodes = np.eye(pins+len(sources))
    incidence = nodes[pins-left.astype(int)]-nodes[pins-right.astype(int)]
    passive = incidence[:, :, :pins][:, :, ::-1]
    if loaded:
        # Replace buffered -1 with a real contact on the terminal. A finite
        # trace resistance keeps x[1] continuous even for switched capacitive taps.
        contact = incidence[:, :, pins+1]
        passive = np.concatenate((passive, contact[..., None]), axis=2)
        incidence[:, :, pins+1] = 0.
        idx = np.r_[idx, damper]
        trace = .1*tol(.01)
        g = np.column_stack((g, np.full(count, 1/trace)))
        c = np.column_stack((c, np.zeros(count)))
        passive = np.concatenate((passive, np.broadcast_to(np.eye(pins+1)[-1], (count, 1, pins+1))), axis=1)
    # Accelerate can set spurious FP flags in GEMM. Check the result explicitly below.
    with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
        drive = -incidence[:, :, pins:] @ sources
        if loaded:
            drive = np.concatenate((drive, np.broadcast_to(out, (count, 1, len(out)))), axis=1)
            pins += 1
        pad = np.full(pins, 1e-12)
        if loaded:
            pad[-1] = 100e-12
        pad[:4] = 3e-12
        m = np.diag(pad*tol(.2, pins)) + passive.swapaxes(1, 2) @ (c[..., None]*passive)
        inv = np.linalg.solve(m, passive.swapaxes(1, 2))
        v = eye[idx]+inv @ (c[..., None]*drive)
        drop = drive-passive @ v
        a[:, idx] = inv @ (g[..., None]*drop)
    # Spare junctions are not physical nodes. Keep their dummy poles distinct.
    unused = ~(passive != 0).any(axis=1)
    a[:, idx] -= (unused*np.arange(1, pins+1)*1.37e6)[..., None]*eye[idx]
    if loaded:
        a[:, 1] = (current-load-out/1e4-drop[:, -1]/trace)/cap[:, None]
        v = v[:, :-1]
        if losses is not None:
            losses.update(drop=drop, conductance=g, shunt=shunt)
    a[:, outputs] = 2*np.pi*GBW*(v[:, PINS::2]-v[:, PINS+1::2]-eye[outputs]/1e5)
    # Buffered differential sense voltages, not an implicit comparator reference.
    a[:, -2] = (v[:, 2]-v[:, 3]-eye[-4])/1e-9
    a[:, -1] = (v[:, 0]-v[:, 1]-eye[-3])/.35e-9
    if not np.isfinite(a).all():
        raise ArithmeticError('nonfinite circuit matrix')
    return a[:, :, :size], a[:, :, size:], np.stack((eye[-3], out))
