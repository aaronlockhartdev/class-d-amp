"""Check the observed switching band, not the identity or stability of a periodic orbit."""

from dataclasses import dataclass
from enum import StrEnum
from operator import index

import numpy as np

from socd.sim import Status, Trace
from socd.sim.model import scalar


class ModeStatus(StrEnum):
    IN_BAND = "in_band"
    OUT_OF_BAND = "out_of_band"
    MIXED = "mixed"
    INSUFFICIENT = "insufficient"
    INCOMPLETE = "incomplete"


@dataclass(frozen=True)
class ModeCheck:
    status: ModeStatus
    median_frequency_hz: float | None
    cycles: int
    out_of_band_cycles: int

    @property
    def in_band(self) -> bool:
        """True only when the entire assessed window passes the frequency check."""
        return self.status is ModeStatus.IN_BAND


def check_mode(
    trace: Trace, frequency_range_hz: tuple[float, float], *, start_s: float = 0, min_cycles: int = 5
) -> ModeCheck:
    """Check all complete bridge cycles after settling against an inclusive expected band.

    OUT_OF_BAND requires sustained operation on one side. A mix of modes, even
    a short excursion, or an unexplained gap in an otherwise in-band run is MIXED.
    """
    low, high = (scalar(f, "frequency") for f in frequency_range_hz)
    start = scalar(start_s, "start_s")
    if not 0 < low < high or start < 0:
        raise ValueError("need an increasing positive frequency band and nonnegative start_s")
    if isinstance(min_cycles, bool) or index(min_cycles) < 1:
        raise ValueError("min_cycles must be a positive integer")
    if trace.status != Status.OK:
        return ModeCheck(ModeStatus.INCOMPLETE, None, 0, 0)
    if start >= trace.duration_s:
        raise ValueError("start_s must precede the end of the trace")
    rises = trace.switching_times_s[trace.switching_levels == 1]
    rises = rises[np.searchsorted(rises, start) :]
    hz = 1 / np.diff(rises)
    below, above = hz < low, hz > high
    outside = int(np.count_nonzero(below | above))
    if hz.size < min_cycles:
        status = ModeStatus.INSUFFICIENT
    elif below.all() or above.all():
        status = ModeStatus.OUT_OF_BAND
    elif outside or max(rises[0] - start, trace.duration_s - rises[-1]) > 1 / low:
        status = ModeStatus.MIXED
    else:
        status = ModeStatus.IN_BAND
    return ModeCheck(status, float(np.median(hz)) if hz.size else None, hz.size, outside)
