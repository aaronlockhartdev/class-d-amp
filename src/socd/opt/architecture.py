"""Typed and compact feedback paths over one shared LC, or an entire rational loop."""
from dataclasses import dataclass, replace

import numpy as np
from scipy.stats import qmc

from socd.sim import Loop

from ._shorthand import parse
from .controller import Controller, _Pair, degree, layout, physical
from .space import NOMINAL, _amplifier, _coordinates, _roots


def _factors(spec, coords, size, *, sort=True):
    """Conjugate pairs first, then reals, so only the last section can be first order."""
    pairs, real = [], []
    gain = np.ones(size)
    for root in spec:
        w = 2*np.pi*next(coords)
        if root.frequency == 0:
            real.append(w)
            gain *= 2*np.pi*1e3
            continue
        if root.right_half_plane:
            w = -w
        if isinstance(root, _Pair):
            pairs.extend(_roots(w, next(coords)))
            gain *= w*w
        else:
            real.append(-w)
            gain *= w
    # Match nearby sections to limit internal gain and subtraction of large states.
    if sort and pairs:
        upper = np.column_stack(pairs[::2])
        upper = np.take_along_axis(upper, np.argsort(abs(upper), axis=1), axis=1)
        pairs = [v for root in upper.T for v in (root, root.conjugate())]
    if sort and real:
        real = list(-np.sort(-np.column_stack(real), axis=1).T)
    return pairs + real, gain


def _links(spec, n):
    if spec == "all":
        return tuple((i, j) for i in range(n) for j in range(n))
    if isinstance(spec, str):
        tokens = spec.split(",")
        spec = [tuple(map(int, token.split(":"))) for token in tokens]
        if any(len(p) != 2 or f"{p[0]}:{p[1]}" != t for p, t in zip(spec, tokens, strict=True)):
            raise ValueError("use @all or @source:destination pairs")
    links = tuple((src, dst) for src, dst in spec)
    if (len(set(links)) != len(links)
            or any(type(i) is not int or not 0 <= i < n for pair in links for i in pair)):
        raise ValueError("expected unique source:destination controller indices, starting at zero")
    return links


@dataclass(frozen=True, init=False)
class Architecture:
    """Typed controller paths and CLI shorthand compile to the same parameter slots."""
    feedback: str
    paths: tuple[Controller, ...]
    links: tuple[tuple[int, int], ...]
    bare: bool
    shorthand: bool
    _slots: tuple
    parameters: tuple

    def __init__(self, feedback: str, *, reference=None):
        label, paths, links = parse(feedback)
        if reference is not None:
            paths = (replace(paths[0], reference=reference), *paths[1:])
        self._bind(label, paths, links, bare=False)
        if not 3 <= self.order <= 12 or not self.dimension:
            raise ValueError("need total order 3–12 and at least one free parameter")

    @classmethod
    def from_paths(cls, *paths: Controller, links=()):
        """Sum controllers over one LC plant; use named sensors and explicit reference routing."""
        model = object.__new__(cls)
        model._bind(None, paths, links, False)
        return model

    @classmethod
    def transfer(cls, controller: Controller):
        """Optimize the entire feedback function, with delay but no assumed output filter."""
        if controller.taps or controller.sensor != "voltage" or not controller.poles:
            raise ValueError("a complete transfer needs one signal and at least one pole")
        model = object.__new__(cls)
        model._bind("transfer", (replace(controller, sensor="bridge"),), (), True)
        return model

    def _bind(self, label, paths, links, bare):
        if not paths or not all(isinstance(p, Controller) for p in paths):
            raise ValueError("supply at least one controller")
        resolved = []
        for i, path in enumerate(paths):
            if path.reference is None:
                if (i == 0 and path.sensor == "voltage") or any(p.frequency == 0 for p in path.poles):
                    reference = "error"
                else:
                    reference = "none" if i else "comparator"
                path = replace(path, reference=reference)
            resolved.append(path)
        n = sum(degree(p.poles) for p in paths)
        links = _links(links, n)
        slots, parameters = layout(resolved, links)
        object.__setattr__(self, "feedback", label or " + ".join(p.sensor for p in paths))
        object.__setattr__(self, "paths", tuple(resolved))
        object.__setattr__(self, "links", links)
        object.__setattr__(self, "bare", bare)
        object.__setattr__(self, "shorthand", label is not None and not bare)
        object.__setattr__(self, "_slots", slots)
        object.__setattr__(self, "parameters", parameters)

    @property
    def order(self):
        return (0 if self.bare else 2) + sum(degree(p.poles) for p in self.paths)

    @property
    def dimension(self):
        return len(self.parameters)

    def values(self, points):
        """Searchable physical values by name, one array per independent coordinate."""
        x = _coordinates(points, self.dimension)
        return {name: physical(col, bounds, kind)
                for col, (name, bounds, kind) in zip(x.T, self.parameters, strict=True)}

    def _coordinates(self, x):
        values = self.values(x)
        return (values[key] if isinstance(key, str) else np.full(len(x), key) for key in self._slots)

    def describe(self):
        """Show the physical signal paths, including fixed values and tied coordinates."""
        lines = [f"Order {self.order}, {self.dimension} free parameters"]
        names = {name: f"x{i}" for i, (name, _, _) in enumerate(self.parameters)}
        slots = iter(names[k] if isinstance(k, str) else f"{k:g}" for k in self._slots)

        def roots(group):
            items = []
            for root in group:
                f = next(slots)
                desc = f"pair({f}, Q={next(slots)})" if isinstance(root, _Pair) else f"real({f})"
                items.append(("RHP " if root.right_half_plane else "") + desc)
            return ", ".join(items) or "none"

        for i, path in enumerate(self.paths):
            lines.append(f"path{i}: {path.sensor}, reference={path.reference}, "
                         f"poles=[{roots(path.poles)}], zeros=[{roots(path.zeros)}], gain={next(slots)}")
            for tap in path.taps:
                weights = [next(slots) for _ in range(degree(path.poles))]
                lines.append(f"  {tap} tap: states={weights}, direct={next(slots)}")
        for source, dest in self.links:
            lines.append(f"state {source} -> {dest}: {next(slots)} /s")
        for name, bounds, kind in self.parameters:
            lines.append(f"{names[name]}: {name} [{bounds.low:g}, {bounds.high:g}] ({kind})")
        return "\n".join(lines)

    @classmethod
    def voltage_structures(cls, order, *, integrators=True):
        """Enumerate proper minimum-phase root counts, not permutations of roots."""
        if order not in range(3, 13):
            raise ValueError("expected total order 3–12")

        def counts(n):
            return ["r"*(n-2*pairs) + "c"*pairs or "0" for pairs in range(n//2+1)]

        degree = order - 2
        structures = []
        for ideal in range(degree + 1 if integrators else 1):
            for leaky in range(degree - ideal + 1 if integrators else 1):
                for other in counts(degree - ideal - leaky):
                    poles = "i"*ideal + "l"*leaky + other.rstrip("0")
                    # A pure chain with no zeros has no parameter to optimize.
                    for n in range(int(ideal == degree), degree + 1):
                        structures.extend(cls(f"v-{poles}-{z}") for z in counts(n))
        return structures

    def sobol(self, power, seed):
        return qmc.Sobol(self.dimension, rng=np.random.default_rng(seed)).random_base2(power)

    @property
    def _voltage_only(self):
        p = self.paths[0]
        return len(self.paths) == 1 and not p.taps and not self.links and (self.bare or p.sensor == "voltage")

    @property
    def error_feedback(self):
        return any(p.reference == "error" for p in self.paths)

    def screen_batch(self, points, plant):
        """Keep an unresolved pencil from aborting a population of unrelated designs."""
        if self._voltage_only and not self.error_feedback:
            return self.decode(points, plant), np.zeros(len(points), bool)
        matrices, reference = self._matrices(_coordinates(points, self.dimension), plant)

        def build():
            if self.error_feedback:
                amp = _amplifier(matrices, plant.delay_s, reference, batch=True)
                return amp, amp.loop
            loop = Loop(*matrices, plant.delay_s)
            return loop, loop

        failed = np.zeros(len(points), bool)
        try:
            model, loop = build()
        except np.linalg.LinAlgError:
            for i, row in enumerate(zip(*matrices, strict=True)):
                try:
                    Loop(*row, plant.delay_s)
                except np.linalg.LinAlgError:
                    failed[i] = True
            # Keep row indices and batch shape. A disconnected comparator has no roots.
            matrices[2][failed] = 0.
            matrices[3][failed] = 0.
            model, loop = build()
        hz = np.geomspace(20., 4e6, 12)
        failed |= ~_consistent(matrices, loop, plant.delay_s, hz)
        if self._voltage_only:
            expected = self.decode(points, plant).response(hz)
            failed |= ~np.isclose(loop.response(hz), expected, rtol=1e-6, atol=1e-12).all(axis=1)
        return model, failed

    def decode(self, points, plant=NOMINAL):
        x = _coordinates(points, self.dimension)
        if self._voltage_only:
            # Retain the supplied roots on the fast population path.
            path = self.paths[0]
            coords = self._coordinates(x)
            p, kp = _factors(path.poles, coords, len(x))
            z, kz = _factors(path.zeros, coords, len(x))
            gain = kp/kz * next(coords)
            if not self.bare:
                zeros, poles, scale = plant.voltage_factors()
                p.extend(poles)
                z.extend(zeros)
                gain *= scale
            return Loop.from_zpk(np.column_stack(np.broadcast_arrays(*z)) if z else [],
                                 np.column_stack(np.broadcast_arrays(*p)), gain, plant.delay_s)
        matrices, _ = self._matrices(x, plant)
        return Loop(*matrices, plant.delay_s)

    def amplifier(self, point, plant=NOMINAL):
        matrices, reference = self._matrices(_coordinates([point], self.dimension), plant)
        amp = _amplifier(matrices, plant.delay_s, reference)
        # A very wide root spread can erase low-frequency terms in the realization.
        hz = np.geomspace(20., 4e6, 128)
        expected = self.decode([point], plant) if self._voltage_only else amp.loop
        if not (_consistent(matrices, expected, plant.delay_s, hz).item()
                and np.allclose(amp.loop.response(hz), expected.response(hz), rtol=1e-6, atol=1e-12)):
            raise ArithmeticError("ill-conditioned controller realization")
        return amp

    def _matrices(self, x, plant):
        if self.bare:
            a = np.zeros((len(x), self.order, self.order))
            b = np.zeros((len(x), self.order))
        else:
            a, b = plant.matrices(len(x), self.order)
        c, d = np.zeros_like(b), np.zeros(len(x))
        br, dr = np.zeros_like(b), np.zeros_like(d)
        coords = self._coordinates(x)
        start = 0 if self.bare else 2
        for path in self.paths:
            # Keep typed links attached to the same section when frequencies cross.
            sort = self.shorthand or not (path.taps or self.links)
            p, kp = _factors(path.poles, coords, len(x), sort=sort)
            z, kz = _factors(path.zeros, coords, len(x), sort=sort)
            weight = kp/kz * next(coords)
            # Each additional sensor can drive every controller state independently.
            out = np.zeros_like(c)
            feed = np.zeros_like(d)
            _inject(path.sensor, 1., out, feed)
            # Integrate sensor error, not feedback alone. Never retune for a load corner.
            ref = 0.
            if path.reference == "error":
                ref = -1/NOMINAL.load_ohm if path.sensor == "current" else -1.
            elif path.reference == "comparator":
                dr -= 1.
            scales = []
            for k in range(0, len(p), 2):
                pair, top = p[k:k+2], z[k:k+2]
                i = start+k
                j = i+len(pair)-1
                w = np.maximum.reduce([np.abs(r) for r in pair])
                w = np.where(w > 0, w, 2*np.pi*1e3)
                scales.extend([w]*len(pair))
                # Normalized polynomial in s/w, never expand more than two roots.
                num = _coefficients(top, w)
                den = _coefficients(pair, w)
                # Keep large gains out of A; apply them once at the output.
                scale = np.maximum.reduce([abs(t) for t in num])
                num = tuple(t/scale for t in num)
                weight *= scale*w**(len(top)-len(pair))
                a[:, j, :i] = w[:, None] * out[:, :i]
                b[:, j] = w*feed
                br[:, j] = w*ref
                if j > i:
                    a[:, i, j] = w
                direct = num[j-i+1]
                out[:, :i] *= direct[:, None]
                feed *= direct
                ref = ref*direct
                for h in range(j-i+1):
                    a[:, j, i+h] = -w*den[h]
                    out[:, i+h] = num[h] - direct*den[h]
            for sensor in path.taps:
                for i, w in enumerate(scales, start):
                    _inject(sensor, next(coords)*w, a[:, i], b[:, i])
                _inject(sensor, next(coords), out, feed)
            c += weight[:, None]*out
            d += weight*feed
            dr += weight*ref
            start += len(p)
        for source, dest in self.links:
            a[:, 2+dest, 2+source] += next(coords)
        return (a, b, c, d), (br, dr)


def _consistent(matrices, loop, delay, hz):
    """Spot-check the factored response against the state equations, row by row."""
    a, b, c, d = matrices
    s = 2j*np.pi*hz
    lhs = s[:, None, None]*np.eye(b.shape[1]) - a[:, None]
    state = np.linalg.solve(lhs, b[:, None, :, None])[..., 0]
    direct = (np.sum(c[:, None]*state, axis=-1) + d[:, None])*np.exp(-s*delay)
    return np.isclose(direct, loop.response(hz), rtol=1e-6, atol=1e-12).all(axis=1)

def _inject(sensor, gain, state, direct):
    if sensor == "bridge":
        direct += gain
    else:
        state[:, 0 if sensor == "current" else 1] += gain


def _coefficients(roots, w):
    one = np.ones_like(w)
    if not roots:
        return one, 0*one, 0*one
    if len(roots) == 1:
        return -roots[0]/w, one, 0*one
    a, b = roots
    return (a*b).real/w**2, -(a+b).real/w, one
