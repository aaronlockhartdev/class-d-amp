"""Translate human-readable and compact CLI notation to typed controllers."""
from .controller import (
    LIMITS,
    ComplexPolePair,
    ComplexZeroPair,
    Controller,
    Range,
    RealPole,
    RealZero,
)

SENSORS = {"v": "voltage", "i": "current", "u": "bridge"}
POLES = {"r": "real", "c": "pair", "i": "origin", "l": "low"}
ZEROS = {"r": "real", "c": "pair", "R": "rhp-real", "C": "rhp-pair"}


def _compact(block):
    if ":" not in block:
        return block.strip()

    def codes(words, names):
        lookup = {name: k for k, name in names.items()}
        try:
            return "".join(lookup[w] for w in words.split())
        except KeyError as exc:
            raise ValueError(f"unknown {exc}; use {', '.join(lookup)}") from None

    sensors, _, factors = block.partition(":")
    fields = {}
    for item in factors.split():
        key, _, roots = item.partition("=")
        if key not in ("poles", "zeros") or not all(roots.split(',')) or key in fields:
            raise ValueError("use e.g. 'voltage: poles=origin,real zeros=real,real'")
        fields[key] = roots.replace(",", " ")
    if not fields:
        raise ValueError("specify poles or zeros, using none for an empty list")
    p = fields.get("poles", "none")
    z = fields.get("zeros", "none")
    p = "0" if p == "none" else codes(p, POLES)
    z = "0" if z == "none" else codes(z, ZEROS)
    return f"{codes(sensors, SENSORS)}-{p}-{z}"


def _roots_for(spec, pole):
    if spec == "0":
        return ()
    if not spec or not set(spec) <= (POLES if pole else ZEROS).keys():
        raise ValueError("expected poles r/c/i/l or zeros r/c/R/C; use 0 for none")
    roots = []
    for kind in spec:
        hz = 0. if kind == "i" else Range(1., 1e3) if kind == "l" else Range(1e3, 4e6)
        if kind.lower() == "c":
            pair = ComplexPolePair if pole else ComplexZeroPair
            roots.append(pair(hz, Range(.51, 16.), right_half_plane=kind.isupper()))
        else:
            real = RealPole if pole else RealZero
            roots.append(real(hz, right_half_plane=kind.isupper()))
    return tuple(roots)


def _path(block, first):
    if block.count("-") != 2:
        raise ValueError("expected sensors-poles-zeros, e.g. v-rc-rc")
    sensors, poles, zeros = block.split("-")
    if not sensors or not set(sensors) <= SENSORS.keys():
        raise ValueError("expected voltage, current or bridge sensors (v/i/u)")
    sensor, *taps = [SENSORS[s] for s in sensors]
    limit = LIMITS[sensor]
    return Controller(sensor=sensor, taps=taps, poles=_roots_for(poles, True), zeros=_roots_for(zeros, False),
                      gain=1. if first else Range(-limit, limit),
                      reference="error" if "i" in poles or "l" in poles else None)


def parse(feedback):
    if not isinstance(feedback, str):
        raise TypeError("use Architecture.from_paths for Python controllers")
    blocks, separator, links = feedback.partition("@")
    blocks = [_compact(s) for s in blocks.split("+")]
    if not blocks[0].startswith("v"):
        raise ValueError("start with a voltage path, e.g. v-rc-rc+i-r-r")
    paths = tuple(_path(block, not i) for i, block in enumerate(blocks))
    return "+".join(blocks) + separator + links, paths, links if separator else ()


def legacy_reference(feedback):
    """Primary route in shorthand checkpoints predating voltage-error injection."""
    return parse(feedback)[1][0].reference or "comparator"
