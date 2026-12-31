"""Compare observed cycles with a caller-selected periodic branch."""

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from operator import index

import numpy as np
from numba import njit

from socd.sim import Cycle, Trace
from socd.sim._batch import ResultBatch, column, offsets
from socd.sim.model import positive

from ._windows import Windows


class Branch:
    """One continuous, stable mode of one circuit: switching frequency against duty.

    Supply four or more cycles of the same loop with strictly increasing
    duties, including exactly 0.5. Choose them explicitly where several modes
    coexist. Cover every duty the signal reaches, not just the idle point.
    """

    def __init__(self, cycles: Iterable[Cycle]):
        self.cycles = tuple(cycles)
        if not all(isinstance(c, Cycle) for c in self.cycles):
            raise TypeError("expected Cycle objects, one per duty")
        self.duty = np.array([c.duty for c in self.cycles])
        if len(self.cycles) < 4 or np.any(np.diff(self.duty) <= 0) or 0.5 not in self.duty:
            raise ValueError("provide at least four increasing duty samples including idle")
        if any(c.stable is not True for c in self.cycles):
            raise ValueError("a branch needs stable cycles")
        self.loop = self.cycles[0].state.loop
        if any(c.state.loop is not self.loop for c in self.cycles):
            raise ValueError("cycles must belong to the same loop")
        self.frequency_hz = np.array([c.frequency_hz for c in self.cycles])

    @property
    def idle(self) -> Cycle:
        """The cycle at duty 0.5."""
        return self.cycles[np.searchsorted(self.duty, 0.5)]

    @property
    def min_frequency_hz(self) -> float:
        """Lowest switching frequency over the sampled duties."""
        return float(self.frequency_hz.min())


class ModeStatus(StrEnum):
    """How the observed cycles relate to the expected branch."""

    ON_BRANCH = "on_branch"
    OFF_BRANCH = "off_branch"
    MIXED = "mixed"
    DUTY_RANGE = "duty_range"
    INSUFFICIENT = "insufficient"
    INCOMPLETE = "incomplete"


@dataclass(frozen=True)
class ModeCheck:
    """Observed cycle counts, median frequency and largest relative deviation from the branch."""

    status: ModeStatus
    median_frequency_hz: float | None
    max_deviation: float | None
    cycles: int
    off_branch_cycles: int
    out_of_range_cycles: int

    @property
    def on_branch(self) -> bool:
        """True only when every cycle in the assessed window agrees with the branch."""
        return self.status is ModeStatus.ON_BRANCH


class ModeCheckBatch(ResultBatch):
    """One operating-mode check per trace. Missing frequencies and deviations are NaN."""

    status = column("_status")
    median_frequency_hz = column("_median")
    max_deviation = column("_deviation")
    cycles = column("_cycles")
    off_branch_cycles = column("_off")
    out_of_range_cycles = column("_beyond")

    def __init__(self, rows):
        super().__init__((len(rows),))
        self._status = np.array([r.status.value for r in rows], dtype=str)
        self._median = np.array([r.median_frequency_hz for r in rows], dtype=float)
        self._deviation = np.array([r.max_deviation for r in rows], dtype=float)
        self._cycles = np.array([r.cycles for r in rows], dtype=int)
        self._off = np.array([r.off_branch_cycles for r in rows], dtype=int)
        self._beyond = np.array([r.out_of_range_cycles for r in rows], dtype=int)

    @property
    def on_branch(self):
        return self.status == ModeStatus.ON_BRANCH.value

    @classmethod
    def _concat(cls, parts):
        return cls([r for part in parts for r in part])

    def _item(self, i):
        return ModeCheck(
            ModeStatus(self._status[i]),
            _optional(self._median[i]),
            _optional(self._deviation[i]),
            int(self._cycles[i]),
            int(self._off[i]),
            int(self._beyond[i]),
        )


def _optional(value):
    return None if np.isnan(value) else float(value)


_CODES = tuple(ModeStatus)


@njit(cache=True, nogil=True)
def _cycles(
    edges,
    bounds,
    starts,
    ends,
    complete,
    tables,
    table_bounds,
    table,
    rtol,
    minimum,
    status,
    counts,
    values,
    lo,
    hi,
):
    for i in range(lo, hi):
        if not complete[i]:
            status[i] = 5
            continue
        # Alternating edges, starting with a rise.
        t = edges[bounds[i] : bounds[i + 1]]
        first = np.searchsorted(t[::2], starts[i])
        count = max(0, (len(t) + 1) // 2 - first - 1)
        duty, hz = tables[:, table_bounds[table[i]] : table_bounds[table[i] + 1]]
        observed = np.empty(count)
        off = beyond = s = 0
        worst = -1.0
        for k in range(count):
            j = 2 * (first + k)
            period = t[j + 2] - t[j]
            observed[k] = 1 / period
            h = (t[j + 1] - t[j]) / period
            if not duty[0] - 1e-9 <= h <= duty[-1] + 1e-9:
                beyond += 1
                continue
            # Consecutive duties are close: walk from the previous interval.
            while s < len(duty) - 2 and h > duty[s + 1]:
                s += 1
            while s and h < duty[s]:
                s -= 1
            expected = hz[s] + (hz[s + 1] - hz[s]) * (h - duty[s]) / (duty[s + 1] - duty[s])
            deviation = abs(observed[k] / expected - 1)
            worst = max(worst, deviation)
            off += deviation > rtol
        counts[i] = count, off, beyond
        if count:
            values[i, 0] = np.median(observed)
        if worst >= 0:
            values[i, 1] = worst
        if count < minimum:
            status[i] = 4
        elif off:
            status[i] = 1 if off == count - beyond else 2
        elif beyond:
            status[i] = 3
        else:
            # A bridge stuck at either end of the window leaves no complete cycle to judge.
            gap = max(t[2 * first] - starts[i], ends[i] - t[2 * (first + count)])
            status[i] = 2 if gap * np.min(hz) * (1 - rtol) > 1 else 0


def _check(windows, branch, rtol, min_cycles=5):
    branches = [branch] if isinstance(branch, Branch) else list(branch)
    if not branches or not all(isinstance(b, Branch) for b in branches):
        raise TypeError("expected a Branch or a nonempty collection of branches")
    rtol = positive(rtol, "mode_rtol")
    if rtol >= 1:
        raise ValueError("mode_rtol must be below one")
    if isinstance(min_cycles, bool) or index(min_cycles) < 1:
        raise ValueError("min_cycles must be a positive integer")
    # Match by circuit, not position: a scheduler callback only sees a slice of the batch.
    lookup = {b.loop: i for i, b in enumerate(branches)}
    if len(lookup) != len(branches):
        raise ValueError("provide one branch per circuit")
    try:
        table = np.array([lookup[t.initial_state.loop] for t in windows.rows])
    except KeyError:
        raise ValueError("no branch for the circuit of a trace") from None
    edges = [t.switching_times_s[int(t.initial_state.bridge == 1) :] for t in windows.rows]
    n = len(edges)
    codes, counts, values = np.empty(n, int), np.zeros((n, 3), int), np.full((n, 2), np.nan)
    args = (
        np.concatenate(edges),
        offsets(edges),
        windows.start,
        windows.end,
        windows.complete,
        np.hstack([(b.duty, b.frequency_hz) for b in branches]),
        offsets([b.duty for b in branches]),
        table,
        rtol,
        min_cycles,
        codes,
        counts,
        values,
    )
    windows.parallel(lambda a, b: _cycles(*args, a, b), n)
    return [
        ModeCheck(_CODES[code], _optional(hz), _optional(worst), *n)
        for code, (hz, worst), n in zip(codes, values, counts.tolist(), strict=True)
    ]


def check_mode(
    trace: Trace | Iterable[Trace],
    branch: Branch | Iterable[Branch],
    *,
    start_s=0.0,
    min_cycles: int = 5,
    mode_rtol: float = 0.2,
) -> ModeCheck | ModeCheckBatch:
    """Compare each complete rising-edge cycle with the branch frequency at its duty.

    Use one start time in seconds or one per trace. Several branches are
    matched to traces by circuit. mode_rtol is the largest accepted relative
    frequency deviation of a single cycle. Fast modulation and settling move
    cycles away from the periodic solution; another mode is usually much further.
    """
    windows = Windows(trace, start_s)
    rows = _check(windows, branch, mode_rtol, min_cycles)
    return rows[0] if windows.scalar else ModeCheckBatch(rows)
