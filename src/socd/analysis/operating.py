"""Check the observed switching band, not the identity or stability of a periodic orbit."""

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from operator import index

import numpy as np
from numba import njit

from socd.sim import Trace
from socd.sim._batch import ResultBatch, column, offsets
from socd.sim.model import scalar

from ._windows import Windows


class ModeStatus(StrEnum):
    """Observed operating band classification after the measurement start."""

    IN_BAND = "in_band"
    OUT_OF_BAND = "out_of_band"
    MIXED = "mixed"
    INSUFFICIENT = "insufficient"
    INCOMPLETE = "incomplete"


@dataclass(frozen=True)
class ModeCheck:
    """Observed cycle counts and median frequency, or None without a complete period."""

    status: ModeStatus
    median_frequency_hz: float | None
    cycles: int
    out_of_band_cycles: int

    @property
    def in_band(self) -> bool:
        """True only when the entire assessed window passes the frequency check."""
        return self.status is ModeStatus.IN_BAND


class ModeCheckBatch(ResultBatch):
    """One operating-mode check per trace. Missing median frequencies are NaN."""

    status = column("_status")
    median_frequency_hz = column("_median")
    cycles = column("_cycles")
    out_of_band_cycles = column("_outside")

    def __init__(self, rows):
        super().__init__((len(rows),))
        self._status = np.array([r.status.value for r in rows], dtype=str)
        self._median = np.array([r.median_frequency_hz for r in rows], dtype=float)
        self._cycles = np.array([r.cycles for r in rows], dtype=int)
        self._outside = np.array([r.out_of_band_cycles for r in rows], dtype=int)

    @property
    def in_band(self):
        return self.status == ModeStatus.IN_BAND.value

    @classmethod
    def _concat(cls, parts):
        return cls([r for part in parts for r in part])

    def _item(self, i):
        hz = float(self._median[i])
        return ModeCheck(
            ModeStatus(self._status[i]),
            None if np.isnan(hz) else hz,
            int(self._cycles[i]),
            int(self._outside[i]),
        )


@njit(cache=True, nogil=True)
def _cycles(times, bounds, starts, ends, complete, low, high, minimum):
    status = np.empty(len(starts), np.int64)
    median = np.full(len(starts), np.nan)
    cycles = np.zeros(len(starts), np.int64)
    outside = np.zeros(len(starts), np.int64)
    for i in range(len(starts)):
        if not complete[i]:
            status[i] = 4
            continue
        rises = times[bounds[i] : bounds[i + 1]]
        rises = rises[np.searchsorted(rises, starts[i]) :]
        count = max(0, len(rises) - 1)
        cycles[i] = count
        below, above = 0, 0
        if count:
            hz = 1 / np.diff(rises)
            below, above = np.sum(hz < low), np.sum(hz > high)
            outside[i] = below + above
            median[i] = np.median(hz)
        if count < minimum:
            status[i] = 3
        elif below == count or above == count:
            status[i] = 1
        elif outside[i] or max(rises[0] - starts[i], ends[i] - rises[-1]) > 1 / low:
            status[i] = 2
        else:
            status[i] = 0
    return status, median, cycles, outside


def _check(windows, band, min_cycles=5):
    low, high = (scalar(f, "frequency") for f in band)
    if not 0 < low < high:
        raise ValueError("need an increasing positive frequency band")
    if isinstance(min_cycles, bool) or index(min_cycles) < 1:
        raise ValueError("min_cycles must be a positive integer")
    rises = [t.switching_times_s[int(t.initial_state.bridge == 1) :: 2] for t in windows.rows]
    codes, medians, counts, outside = _cycles(
        np.concatenate(rises),
        offsets(rises),
        windows.start,
        windows.end,
        windows.complete,
        low,
        high,
        min_cycles,
    )
    statuses = (
        ModeStatus.IN_BAND,
        ModeStatus.OUT_OF_BAND,
        ModeStatus.MIXED,
        ModeStatus.INSUFFICIENT,
        ModeStatus.INCOMPLETE,
    )
    return [
        ModeCheck(statuses[c], None if np.isnan(hz) else float(hz), int(n), int(o))
        for c, hz, n, o in zip(codes, medians, counts, outside, strict=True)
    ]


def check_mode(
    trace: Trace | Iterable[Trace],
    frequency_range_hz: tuple[float, float],
    *,
    start_s=0.0,
    min_cycles: int = 5,
) -> ModeCheck | ModeCheckBatch:
    """Classify complete rising-edge periods in an inclusive switching band.

    Use one start time in seconds or one per trace. A sustained excursion on
    one side is out of band; intermittent excursions or missing edge coverage
    are mixed. This check cannot establish periodic stability or branch identity.
    """
    windows = Windows(trace, start_s)
    rows = _check(windows, frequency_range_hz, min_cycles)
    return rows[0] if windows.scalar else ModeCheckBatch(rows)
