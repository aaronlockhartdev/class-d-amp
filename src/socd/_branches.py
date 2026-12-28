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
            result.append(Sweep(*row[1:6], codes[0], *values, row[0], i))
    return result


def selected_sweep(circuits, runs, duties, data, codes, single):
    """Match the exact selected samples; never recompute a return map."""
    state = np.full(codes.shape, StabilityStatus.SKIPPED, dtype=np.int8)
    state[codes == SolveStatus.INVALID_WAVEFORM] = StabilityStatus.INVALID_WAVEFORM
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
    values = (*data[:5], codes, state, refined, eigen, radius, decay, duties)
    return Sweep(*(x[0] if single else x for x in values)), competitors, stable
