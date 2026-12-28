"""Fixed structures with independently placed roots and one shared physical LC."""
from dataclasses import dataclass

import numpy as np
from scipy.stats import qmc

from socd import Loop

from .space import NOMINAL, _amplifier, _coordinates, _plant, _roots


def _degree(spec):
    return len(spec) + spec.lower().count("c")


def _factors(spec, coords, size):
    """Conjugate pairs first, then reals, so only the last section can be first order."""
    pairs, real = [], []
    gain = np.ones(size)
    for kind in spec:
        if kind == "i":
            real.append(np.zeros(size))
            gain *= 2*np.pi*1e3
            continue
        x = next(coords)
        w = 2*np.pi * (1000**x if kind == "l" else 1e3 * 4000**x)
        if kind.isupper():
            w = -w
        if kind.lower() == "c":
            pairs.extend(_roots(w, .51 * (16/.51)**next(coords)))
            gain *= w*w
        else:
            real.append(-w)
            gain *= w
    # Match nearby sections to limit internal gain and subtraction of large states.
    if pairs:
        upper = np.column_stack(pairs[::2])
        upper = np.take_along_axis(upper, np.argsort(abs(upper), axis=1), axis=1)
        pairs = [v for root in upper.T for v in (root, root.conjugate())]
    if real:
        real = list(-np.sort(-np.column_stack(real), axis=1).T)
    return pairs + real, gain


def _gain(sensor, x):
    # Signed weights with finer resolution near zero (especially for bridge feedback).
    return {"v": 2., "i": .1, "u": .01}[sensor] * np.sinh(6*(2*x-1))/np.sinh(6.)


@dataclass(frozen=True)
class Architecture:
    """Each sensors-poles-zeros block owns its states. '+' sums parallel blocks."""
    feedback: str

    def __post_init__(self):
        if not isinstance(self.feedback, str) or not self.feedback.startswith("v"):
            raise ValueError("start with the voltage path, e.g. v-rc-rc+i-r-r")
        for sensors, poles, zeros in self.paths:
            if (not sensors or len(set(sensors)) != len(sensors) or set(sensors) - set("viu")
                    or set(poles) - set("rcli") or set(zeros) - set("rcRC")
                    or _degree(zeros) > _degree(poles)):
                raise ValueError("expected proper sensors-poles-zeros blocks (viu, rcli, rcRC; 0 for none)")
        if not 3 <= self.order <= 12 or not self.dimension:
            raise ValueError("need total order 3–12 and at least one free parameter")

    @property
    def paths(self):
        paths = []
        for block in self.feedback.partition("@")[0].split("+"):
            sensors, poles, zeros = block.split("-")
            if not poles or not zeros:
                raise ValueError("use 0 for an empty root list")
            paths.append((sensors, "" if poles == "0" else poles, "" if zeros == "0" else zeros))
        return paths

    @property
    def order(self):
        return 2 + sum(_degree(p) for _, p, _ in self.paths)

    @property
    def links(self):
        """Controller-state links in coordinate order, as (source, destination)."""
        _, separator, spec = self.feedback.partition("@")
        if not separator:
            return ()
        n = self.order - 2
        if spec == "all":
            return tuple((i, j) for i in range(n) for j in range(n))
        links = []
        for token in spec.split(","):
            source, dest = token.split(":")
            pair = int(source), int(dest)
            if (token != f"{pair[0]}:{pair[1]}" or min(pair) < 0 or max(pair) >= n or pair in links):
                raise ValueError("expected unique source:destination controller indices, starting at zero")
            links.append(pair)
        return tuple(links)

    @property
    def dimension(self):
        return sum(_degree(p) - p.count("i") + _degree(z) + 1 + (len(s)-1)*(_degree(p)+1)
                   for s, p, z in self.paths) - 1 + len(self.links)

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
        return self.feedback.startswith("v-") and "+" not in self.feedback and not self.links

    @property
    def error_feedback(self):
        return any("i" in poles or "l" in poles for _, poles, _ in self.paths)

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
            _, poles, zeros = self.paths[0]
            coords = iter(x.T)
            p, kp = _factors(poles, coords, len(x))
            z, kz = _factors(zeros, coords, len(x))
            lc = plant.inductance_h * plant.capacitance_f
            p.extend(np.roots([lc, plant.inductance_h / plant.load_ohm, 1.]))
            return Loop.from_zpk(np.column_stack(z) if z else [], np.column_stack(np.broadcast_arrays(*p)),
                                 kp/kz/lc, plant.delay_s)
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
        a, b = _plant(plant, len(x), self.order)
        c, d = np.zeros_like(b), np.zeros(len(x))
        br, dr = np.zeros_like(b), np.zeros_like(d)
        coords = iter(x.T)
        start = 2
        for path, (sensors, poles, zeros) in enumerate(self.paths):
            p, kp = _factors(poles, coords, len(x))
            z, kz = _factors(zeros, coords, len(x))
            weight = kp/kz
            if path:
                weight *= _gain(sensors[0], next(coords))
            # Each additional sensor can drive every controller state independently.
            out = np.zeros_like(c)
            feed = np.zeros_like(d)
            _inject(sensors[0], 1., out, feed)
            # Integrate sensor error, not feedback alone. Never retune for a load corner.
            ref = 0.
            if "i" in poles or "l" in poles:
                ref = -1/NOMINAL.load_ohm if sensors[0] == "i" else -1.
            elif not path:
                dr.fill(-1.)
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
            for sensor in sensors[1:]:
                for i, w in enumerate(scales, start):
                    _inject(sensor, _gain(sensor, next(coords))*w, a[:, i], b[:, i])
                _inject(sensor, _gain(sensor, next(coords)), out, feed)
            c += weight[:, None]*out
            d += weight*feed
            dr += weight*ref
            start += len(p)
        for source, dest in self.links:
            # Signed transconductance/capacitance rate, with fine resolution near zero.
            rate = 2*np.pi*4e6*np.sinh(12*(2*next(coords)-1))/np.sinh(12.)
            a[:, 2+dest, 2+source] += rate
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
    if sensor == "u":
        direct += gain
    else:
        state[:, 0 if sensor == "i" else 1] += gain


def _coefficients(roots, w):
    one = np.ones_like(w)
    if not roots:
        return one, 0*one, 0*one
    if len(roots) == 1:
        return -roots[0]/w, one, 0*one
    a, b = roots
    return (a*b).real/w**2, -(a+b).real/w, one
