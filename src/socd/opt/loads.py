"""Passive loads for the shared LC output stage."""
from dataclasses import asdict, dataclass, replace

import numpy as np


def _positive(*values):
    return all(isinstance(x, (float, int, np.floating, np.integer)) and not isinstance(x, bool)
               and np.isfinite(x) and x > 0 for x in values)


@dataclass(frozen=True)
class Speaker:
    """Voice coil in series with a parallel motional RLC. Ratios refer to nominal ohms."""
    coil_h: float
    resonance_hz: float
    q: float
    dc_ratio: float = .8
    peak_ratio: float = 5.
    loss_ohm: float | None = None  # Optional resistance across the coil inductance.

    def __post_init__(self):
        if (not _positive(self.coil_h, self.resonance_hz, self.q, self.dc_ratio, self.peak_ratio)
                or self.peak_ratio <= self.dc_ratio
                or (self.loss_ohm is not None and not _positive(self.loss_ohm))):
            raise ValueError('expected positive speaker parameters and peak_ratio > dc_ratio')

    def components(self, nominal_ohm):
        w = 2*np.pi*self.resonance_hz
        re = self.dc_ratio*nominal_ohm
        rm = self.peak_ratio*nominal_ohm - re
        return re, self.coil_h, rm, rm/(w*self.q), self.q/(w*rm)


@dataclass(frozen=True)
class Plant:
    """load_ohm is the resistance, speaker rating, or None for an open circuit."""
    load_ohm: float | None = 4.
    inductance_h: float = 30e-6
    capacitance_f: float = 680e-9
    delay_s: float = 150e-9
    speaker: Speaker | None = None
    parallel_rc: tuple[float, float] | None = None

    def __post_init__(self):
        if (not _positive(self.inductance_h, self.capacitance_f)
                or (not _positive(self.delay_s) and self.delay_s != 0)
                or (self.load_ohm is not None and not _positive(self.load_ohm))):
            raise ValueError('expected positive R, L, C and nonnegative delay')
        if self.load_ohm is None and (self.speaker is not None or self.parallel_rc is not None):
            raise ValueError('open circuit cannot include a speaker or shunt')
        if isinstance(self.speaker, dict):  # Study JSON
            object.__setattr__(self, 'speaker', Speaker(**self.speaker))
        if self.speaker is not None and not isinstance(self.speaker, Speaker):
            raise TypeError('expected a Speaker')
        if self.parallel_rc is not None:
            rc = self.parallel_rc
            if not isinstance(rc, (tuple, list)) or len(rc) != 2 or not _positive(*rc):
                raise ValueError('parallel_rc must be a positive (ohms, farads) pair')
            object.__setattr__(self, 'parallel_rc', tuple(rc))

    def config(self):
        """Preserve the original resistive checkpoint and CSV fields."""
        return {k: v for k, v in asdict(self).items() if v is not None or k == 'load_ohm'}

    def matrices(self, size, order):
        # Append load states *after* the controller so tap and link indices never move.
        n = order + 3*(self.speaker is not None) + (self.parallel_rc is not None)
        a = np.zeros((size, n, n))
        b = np.zeros((size, n))
        a[:, 0, 1] = -1/self.inductance_h
        b[:, 0] = 1/self.inductance_h
        a[:, 1, 0] = 1/self.capacitance_f
        if self.speaker is not None:
            re, le, rm, lm, cm = self.speaker.components(self.load_ohm)
            # Load coordinates: coil current, motional voltage, motional inductor current.
            i = order
            # Eliminate the junction of Re and (Le || Rloss); Le current is a state.
            g = 0. if self.speaker.loss_ohm is None else 1/(re+self.speaker.loss_ohm)
            k = 1-re*g
            a[:, 1, 1] = -g/self.capacitance_f
            a[:, 1, i:i+2] = (-k/self.capacitance_f, g/self.capacitance_f)
            a[:, i, 1] = k/le
            a[:, i, i:i+2] = (-re*k/le, -k/le)
            a[:, i+1, 1] = g/cm
            a[:, i+1, i:i+3] = (k/cm, -(g+1/rm)/cm, -1/cm)
            a[:, i+2, i+1] = 1/lm
        elif self.load_ohm is not None:
            a[:, 1, 1] = -1/(self.load_ohm*self.capacitance_f)
        if self.parallel_rc is not None:
            r, c = self.parallel_rc
            a[:, 1, 1] -= 1/(r*self.capacitance_f)
            a[:, 1, -1] = 1/(r*self.capacitance_f)
            a[:, -1, 1] = 1/(r*c)
            a[:, -1, -1] = -1/(r*c)
        return a, b

    def voltage_factors(self):
        """Bridge to capacitor voltage. Its zeros are the load's clamped-port poles."""
        lc = self.inductance_h*self.capacitance_f
        if self.speaker is None and self.parallel_rc is None:
            loss = 0. if self.load_ohm is None else self.inductance_h/self.load_ohm
            return [], list(np.roots([lc, loss, 1.])), 1/lc
        a = self.matrices(1, 2)[0][0]
        return list(np.linalg.eigvals(a[2:, 2:])), list(np.linalg.eigvals(a)), 1/lc


@dataclass(frozen=True)
class _PlantBatch:
    """One load topology, paired component and delay values per population row."""
    plants: tuple[Plant, ...]
    delay_s: np.ndarray

    def matrices(self, size, order):
        if len(self.plants) == 1:
            return self.plants[0].matrices(size, order)
        a, b = zip(*(p.matrices(1, order) for p in self.plants), strict=True)
        return np.concatenate(a), np.concatenate(b)

    def voltage_factors(self):
        if len(self.plants) == 1:
            return self.plants[0].voltage_factors()
        z, p, gain = zip(*(plant.voltage_factors() for plant in self.plants), strict=True)
        return list(np.asarray(z).T), list(np.asarray(p).T), np.asarray(gain)


NOMINAL = Plant()


def speaker_loads(nominal_ohms=(2., 4., 8.), *, verification=False, plant=NOMINAL, include_open=True):
    """Deterministic synthetic loads. Pass a single rating or a sequence of distinct ratings."""
    ratings = (nominal_ohms,) if np.isscalar(nominal_ohms) else tuple(nominal_ohms)
    if not ratings or not _positive(*ratings) or len(set(ratings)) != len(ratings):
        raise ValueError('expected distinct positive nominal impedances')
    ratings = tuple(map(float, ratings))
    if plant.speaker is not None or plant.parallel_rc is not None:
        raise ValueError('supply a plain plant for filter and delay settings')
    loads = [replace(plant, load_ohm=r) for r in ratings]
    if verification:
        loads.extend(replace(plant, load_ohm=r) for r in (min(ratings)*.8, *(r*1.2 for r in ratings))
                     if r not in ratings)
    # Scale inductance with rating to preserve the coil corner frequency across classes.
    profiles = [(.15e-3, 90., 2., .8, 4., 4.), (.65e-3, 40., 4., .85, 6., None)]
    if verification:
        rng = np.random.default_rng(941)
        profiles.extend(rng.uniform([.08e-3, 30, 1, .75, 3, 2], [.9e-3, 150, 6, .95, 8, 30], (18, 6)))
    for r in ratings:
        for le, f, q, dc, peak, loss in profiles:
            speaker = Speaker(le*r/4, f, q, dc, peak, None if loss is None else loss*r)
            loads.append(replace(plant, load_ohm=r, speaker=speaker))
    # Series RC in parallel with a resistor, a capacitive crossover stress rather than a driver fit.
    shunts = [(min(ratings), 3e3), (max(ratings), 12e3)]
    if verification:
        shunts.extend((ratings[i % len(ratings)], f) for i, f in enumerate(np.geomspace(1e3, 20e3, 18)))
    loads.extend(replace(plant, load_ohm=r, parallel_rc=(3*r, 1/(2*np.pi*3*r*f))) for r, f in shunts)
    if include_open:
        loads.append(replace(plant, load_ohm=None))
    return tuple(loads)
