"""Normalized feedback designs. The two LC states count towards total order."""
from dataclasses import dataclass
from operator import index
from typing import Literal

import numpy as np
from scipy.stats import qmc

from socd.sim import Amplifier, Loop


@dataclass(frozen=True)
class Plant:
    load_ohm: float = 4.
    inductance_h: float = 30e-6
    capacitance_f: float = 680e-9
    delay_s: float = 150e-9

    def __post_init__(self):
        values = np.array([self.load_ohm, self.inductance_h, self.capacitance_f, self.delay_s])
        if not np.isfinite(values).all() or np.any(values[:3] <= 0) or self.delay_s < 0:
            raise ValueError("expected positive R, L, C and nonnegative delay")

NOMINAL = Plant()


def _coordinates(points, dimension):
    x = np.asarray(points)
    if (x.ndim != 2 or not len(x) or x.shape[1] != dimension or x.dtype.kind not in "fiu"
            or not np.all((0 <= x) & (x <= 1))):
        raise ValueError(f"expected nonempty rows of {dimension} coordinates in [0, 1]")
    return x.astype(float, copy=False)

@dataclass(frozen=True)
class Space:
    order: int
    feedback: Literal["voltage", "mixed"] = "voltage"

    def __post_init__(self):
        if not 3 <= index(self.order) <= 12 or self.feedback not in ("voltage", "mixed"):
            raise ValueError("expected order 3–12 and voltage or mixed feedback")

    @property
    def dimension(self):
        return 2 * (self.order - 2) + (2 if self.feedback == "mixed" else 0)

    def sobol(self, power, seed):
        """One scrambled net per order; slicing into compute batches doesn't restart it."""
        # Pair the controller draws across both families by projecting the same net.
        sampler = qmc.Sobol(2*(self.order - 2) + 2, rng=np.random.default_rng(seed))
        return sampler.random_base2(power)[:, :self.dimension]

    def _sections(self, points):
        x = _coordinates(points, self.dimension)
        # Each entry is (pole frequency, zero frequency, pole Q, zero Q), in rad/s.
        sections = [(2*np.pi*220e3 * 3**x[:, 0], 2*np.pi*60e3 * 3.5**x[:, 1], None, None)]
        for j in range(2, 2*(self.order - 2), 4):
            pole = 2*np.pi*10e3 * 200**x[:, j]
            zero = pole * 2**(2*x[:, j+1] - 1)
            if j + 2 < 2*(self.order - 2):
                qp = .4 * 20**x[:, j+2]
                qz = qp * 2**(2*x[:, j+3] - 1)
            else:
                qp = qz = None
            sections.append((pole, zero, qp, qz))
        if self.feedback == "voltage":
            current = bridge = np.zeros(len(x))
        else:
            current, bridge = .015*(2*x[:, -2]-1), .00025*(2*x[:, -1]-1)
        return sections, current, bridge

    def values(self, points):
        """Physical section frequencies in Hz, Q values and sensor weights."""
        sections, current, bridge = self._sections(points)
        params = {}
        for i, (pole, zero, qp, qz) in enumerate(sections):
            params[f"pole{i}_hz"] = pole/(2*np.pi)
            params[f"zero{i}_hz"] = zero/(2*np.pi)
            if qp is not None:
                params[f"pole{i}_q"] = qp
                params[f"zero{i}_q"] = qz
        if self.feedback == "mixed":
            params.update(current=current, bridge=bridge)
        return params

    def decode(self, points, plant=NOMINAL):
        """Build a batched Loop for rows in the closed unit cube."""
        sections, current, bridge = self._sections(points)
        if self.feedback == "voltage":
            return _voltage(plant, sections)
        return Loop(*_matrices(plant, sections, self.order, current, bridge), plant.delay_s)

    def amplifier(self, point, plant=NOMINAL):
        """One test realization: comparator injection, normalized bridge measurement."""
        sections, current, bridge = self._sections([point])
        return _amplifier(_matrices(plant, sections, self.order, current, bridge), plant.delay_s)


def _amplifier(matrices, delay, reference=None, *, batch=False):
    a, b, c, d = matrices
    br, dr = (np.zeros_like(b), -np.ones_like(d)) if reference is None else reference
    inputs = np.stack((b, br), axis=2)
    outputs = np.stack((c, np.zeros_like(c)), axis=1)
    direct = np.zeros((len(d), 2, 2))
    direct[:, 0, 0], direct[:, 0, 1], direct[:, 1, 0] = d, dr, 1.
    if batch:
        return Amplifier(a, inputs, outputs, direct, delay)
    return Amplifier(a[0], inputs[0], outputs[0], direct[0], delay)


def _roots(w, q):
    if q is None:
        return [-w]
    alpha = w/(2*q)
    split = np.sqrt((alpha**2 - w**2).astype(complex))
    return [-alpha + split, -alpha - split]


def _voltage(plant, sections):
    lc = plant.inductance_h * plant.capacitance_f
    poles = list(np.roots([lc, plant.inductance_h / plant.load_ohm, 1.]))
    zeros, gain = [], 1/lc
    for wp, wz, qp, qz in sections:
        poles.extend(_roots(wp, qp))
        zeros.extend(_roots(wz, qz))
        gain = gain * (wp/wz)**(1 if qp is None else 2)
    return Loop.from_zpk(np.column_stack(zeros), np.column_stack(np.broadcast_arrays(*poles)), gain, plant.delay_s)


def _plant(plant, size, order):
    a = np.zeros((size, order, order))
    b = np.zeros((size, order))
    a[:, 0, 1] = -1/plant.inductance_h
    a[:, 1, 0] = 1/plant.capacitance_f
    a[:, 1, 1] = -1/(plant.load_ohm*plant.capacitance_f)
    b[:, 0] = 1/plant.inductance_h
    return a, b


def _matrices(plant, sections, order, current, bridge):
    # One physical LC. Feed v_C + current*i_L + bridge*u through the same controller.
    a, b = _plant(plant, len(current), order)
    c = np.zeros_like(b)
    c[:, 0], c[:, 1], d = current, 1., bridge
    i = 2
    for wp, wz, qp, qz in sections:
        # Append a low-pass state (or low-pass and band-pass pair). The previous
        # section's output c*x + d*u drives the new section without extra states.
        j = i if qp is None else i + 1
        a[:, j, :i] = wp[:, None] * c[:, :i]
        a[:, j, i] = -wp
        b[:, j] = wp*d
        direct = (wp/wz)**(j-i+1)
        c[:, :i] *= direct[:, None]
        d = d * direct
        c[:, i] = 1 - direct
        if qp is not None:
            a[:, i, j] = wp
            a[:, j, j] = -wp/qp
            c[:, j] = wp/(wz*qz) - direct/qp
        i = j + 1
    return a, b, c, d
