"""Link detected roots and share stability results with the selected sweep."""
import numpy as np

from .results import SolveStatus, StabilityStatus, Sweep


def _matches(previous, current):
    # Only join mutual nearest neighbours of the same crossing direction.
    if not len(previous) or not len(current):
        return {}
    distance = np.abs(np.log(previous[:, None, 0]) - np.log(current[:, 0]))
    distance[previous[:, None, 5] != current[:, 5]] = np.inf
    nearest = distance.argmin(axis=1)
    return {j: i for j, i in enumerate(distance.argmin(axis=0))
            if nearest[i] == j and distance[i, j] <= np.log(1.25)}


def _runs(packed, track, grid):
    # The common single-mode case needs no pairwise distance matrices.
    if np.array_equal(packed[:, 0], track) and np.all(packed[:, 6] == packed[0, 6]):
        ratios = packed[1:, 1] / packed[:-1, 1]
        if np.all((ratios >= .8) & (ratios <= 1.25)):
            return [packed[np.searchsorted(track, grid)]]

    requested = set(grid)
    previous = np.empty((0, 6))
    active = []
    runs = []
    stops = np.searchsorted(packed[:, 0], track, side="right")
    start = 0
    for duty, stop in zip(track, stops, strict=True):
        roots = packed[start:stop, 1:]
        links = _matches(previous, roots)
        active = [active[links[j]] if j in links else [] for j in range(len(roots))]
        if duty in requested:
            for run, root in zip(active, packed[start:stop], strict=True):
                if not run:
                    runs.append(run)
                run.append(root)
        previous = roots
        start = stop
    return runs


def _sweep(data, codes, timing, duties, loop_index=None):
    frequency, dc_input, gain, slope, clearance = data[:5]
    state, hz, eigen, radius, decay = timing
    return Sweep(frequency_hz=frequency, dc_input=dc_input, dc_gain=gain, edge_slope_per_period=slope,
                 threshold_clearance=clearance, status=codes, stability_status=state, refined_frequency_hz=hz,
                 multipliers=eigen, spectral_radius=radius, decay_time_s=decay, duties=duties, loop_index=loop_index)


def branches(circuits, scan, settings, grids, include_invalid=False):
    result = []
    for i, packed in enumerate(scan.roots):
        grid = grids[i]
        grid = grid[np.isfinite(grid)]
        track = scan.duties[i]
        track = track[(track >= grid[0]) & (track <= grid[-1])]
        packed = packed[(packed[:, 0] >= grid[0]) & (packed[:, 0] <= grid[-1])]
        if not include_invalid:
            packed = packed[np.isfinite(packed[:, 4])]
        for run in _runs(packed, track, grid):
            row = np.asarray(run).T
            circuit = tuple(x[i:i + 1] for x in circuits)
            codes = np.where(np.isfinite(row[4:5]), SolveStatus.OK, SolveStatus.INVALID_WAVEFORM).astype(np.int8)
            cols = np.searchsorted(scan.duties[i], row[0])
            drift = scan.status[-1, i, cols] == SolveStatus.NO_DC_EQUILIBRIUM
            codes[0, drift & (codes[0] == SolveStatus.OK)] = SolveStatus.NO_DC_EQUILIBRIUM
            if scan.timing is None:
                timing = settings._backend.stability_arrays(
                    circuit, row[:1], row[1:2], codes, settings.stability, settings.waveform_points,
                )
                values = [x[0] for x in timing]
            else:
                # Only the selected mode drove refinement. Evaluate other roots once.
                other = scan.metrics[-1, 0, i, cols] != row[1]
                values = [x[i, cols] for x in scan.timing]
                if other.any():
                    timing = settings._backend.stability_arrays(
                        circuit, row[:1, other], row[1:2, other], codes[:, other], True, settings.waveform_points,
                    )
                    for out, extra in zip(values, timing, strict=True):
                        out[other] = extra[0]
            result.append(_sweep(row[1:], codes[0], values, row[0], i))
    return result


def _compact_timing(circuits, scan, settings, grid):
    """Skip branch linking. One attracting competing orbit suffices for the archive."""
    selected = scan.metrics[-1, 0]
    valid = (scan.status[-1] == SolveStatus.OK) & np.isfinite(grid)
    others = []
    for i, roots in enumerate(scan.roots):
        cols = np.searchsorted(scan.duties[i], roots[:, 0])
        mask = valid[i, cols] & np.isfinite(roots[:, 4]) & (roots[:, 1] != selected[i, cols])
        others.append(roots[mask, :2])
    competitors = np.array([len(row) > 0 for row in others])
    stable = np.zeros_like(competitors)
    timing = scan.timing
    if timing is None:
        # Probe the lowest competing mode nearest idle in the same batch as the selected sweep.
        extra = np.full((len(grid), 2), np.nan)
        if settings.stability:
            for i in np.flatnonzero(competitors):
                row = others[i]
                first = np.searchsorted(row[:, 0], row[-1, 0])
                j = first + row[first:, 1].argmin()
                extra[i] = row[j]
                row[j] = row[-1]
                others[i] = row[:-1]
        check = np.column_stack((valid, np.isfinite(extra[:, 0])))
        timing = settings._backend.stability_arrays(
            circuits, np.column_stack((grid, extra[:, 0])), np.column_stack((selected, extra[:, 1])),
            np.where(check, SolveStatus.OK, SolveStatus.NO_BRACKET), settings.stability, settings.waveform_points,
        )
        stable = timing[0][:, -1] == StabilityStatus.STABLE
    if settings.stability:
        for i, row in enumerate(others):
            if len(row) and not stable[i]:
                states = settings._backend.stability_arrays(
                    tuple(x[i:i+1] for x in circuits), row[None, :, 0], row[None, :, 1],
                    np.full((1, len(row)), SolveStatus.OK), True, settings.waveform_points,
                )[0]
                stable[i] = (states == StabilityStatus.STABLE).any()
    return timing, competitors, stable


def selected_timing(circuits, scan, settings, grid, include_branches):
    if not include_branches:
        return None, *_compact_timing(circuits, scan, settings, grid)
    runs = branches(circuits, scan, settings, grid)
    return runs, *_linked_timing(circuits, runs, grid, scan.metrics[-1], scan.status[-1])


def selected_sweep(timing, indices, duties, data, codes, single):
    rows = np.arange(len(duties))[:, None]
    state, hz, eigen, radius, decay = (x[rows, indices] for x in timing)
    missing = ~np.isfinite(duties)
    state[missing] = StabilityStatus.SKIPPED
    state[codes == SolveStatus.INVALID_WAVEFORM] = StabilityStatus.INVALID_WAVEFORM
    state[codes == SolveStatus.NO_DC_EQUILIBRIUM] = StabilityStatus.NO_DC_EQUILIBRIUM
    for values in (hz, eigen, radius, decay):
        values[missing] = np.nan
    timing = state, hz, eigen, radius, decay
    if single:
        return _sweep(data[:, 0], codes[0], (x[0] for x in timing), duties[0])
    return _sweep(data, codes, timing, duties)


def _linked_timing(circuits, runs, duties, data, codes):
    """Match the exact selected samples; never recompute a return map."""
    state = np.full(codes.shape, StabilityStatus.SKIPPED, dtype=np.int8)
    refined, radius, decay = np.full((3, *codes.shape), np.nan)
    eigen = np.full((*codes.shape, max(0, circuits[1].shape[1] - 2)), np.nan + 0j)
    competitors = np.zeros(len(duties), dtype=bool)
    stable = np.zeros_like(competitors)
    for run in runs:
        i = run.loop_index
        cols = np.searchsorted(duties[i], run.duties)
        selected = data[0, i, cols] == run.frequency_hz
        other = ~selected & (codes[i, cols] == SolveStatus.OK)
        competitors[i] |= other.any()
        stable[i] |= (other & run.stable).any()
        for out, values in ((state, run.stability_status), (refined, run.refined_frequency_hz),
                            (eigen, run.multipliers), (radius, run.spectral_radius), (decay, run.decay_time_s)):
            out[i, cols[selected]] = values[selected]
    return (state, refined, eigen, radius, decay), competitors, stable
