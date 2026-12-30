"""CPU switching checks on one feedback design and one physical plant."""
from dataclasses import replace

import numpy as np

from socd.sim import TransientStatus

from .screen import DEFAULT_OPTIONS, DEFAULT_TESTS

_FAILURES = (ArithmeticError, ValueError, np.linalg.LinAlgError)


def recovery(amp, idle, options, *, speaker=False):
    """Check rest startup and overload release against the selected orbit."""
    row = {}
    clip = [[(0., 0.), (.5e-3, sign*2.), (1e-3, 0.)] for sign in (1, -1)]
    tests = [("rest", ["startup"], [0.]), ("target", ["clip_positive", "clip_negative"], clip)]
    for initial, names, schedules in tests:
        # Slow driver modes can take several milliseconds to settle from rest.
        duration = .03 if speaker and initial == "rest" else .003
        try:
            check = amp.recovery(idle, schedules, initial=initial, duration=duration, options=options)
        except _FAILURES as exc:
            row.update(dict.fromkeys(names, f"unresolved: {exc}"))
            continue
        for i, name in enumerate(names):
            if check.status[i] == TransientStatus.OK:
                row[name] = "recovered" if check.recovered[i] else "timeout"
            else:
                row[name] = TransientStatus(check.status[i]).name.lower()

    return row


def tracking(idle_hz, thd, imd, measurements):
    errors = [abs(r.amplitudes[0]/a - 1) for r, (_, a) in zip(thd, measurements.thd, strict=True)]
    errors.extend(abs(r.amplitudes[:2]/a - 1).max() for r, a in zip(imd, measurements.imd_levels, strict=True))
    error = np.max(errors)
    rate = np.min([r.switching_frequency_hz for r in thd+imd])
    gap = np.max([r.max_switching_gap_s for r in thd+imd])
    # Reject obvious off-mode results, not a proof of lock for arbitrary stimuli.
    ok = error <= .01 and rate > idle_hz/2 and gap < 5/idle_hz
    return ok, {"carrier_error": error, "min_rate_hz": rate, "max_gap_s": gap}


def distortion(bench, measurements=DEFAULT_TESTS, *, speaker=False):
    """Measure distortion at prescribed bridge levels, without running recovery."""
    row = {"status": "unresolved"}
    # Match the screen's *output* amplitudes using the averaged input response.
    tests = tuple(dict.fromkeys(measurements.thd))
    levels = tuple(dict.fromkeys(measurements.imd_levels))
    frequencies = list(dict.fromkeys([f for f, _ in tests] + list(measurements.imd_tones)))
    gain = np.abs(bench.response(frequencies))
    if not np.all(np.isfinite(gain) & (gain > 0)):
        return row
    measure = {"bandwidth_hz": measurements.bandwidth_hz}
    if speaker:
        # Reduce spectral leakage from the driver's low-frequency ring-down.
        measure["cycles"] = 16
    response = dict(zip(frequencies, gain, strict=True))
    pair = np.array([response[f] for f in measurements.imd_tones])
    tones = {(f, a): bench.distortion(f, a/response[f], **measure) for f, a in tests}
    pairs = {a: bench.imd(measurements.imd_tones, a/pair, **measure) for a in levels}
    thd = [tones[t] for t in measurements.thd]
    imd = [pairs[a] for a in measurements.imd_levels]
    ok, metrics = tracking(bench.branches[0].refined_frequency_hz.item(), thd, imd, measurements)
    if not ok:
        row["status"] = "off_target"
    elif np.isfinite([r.thd_db for r in thd] + [r.imd_db for r in imd]).all():
        row.update(status="ok", thd_db=max(r.thd_db for r in thd), imd_db=max(r.imd_db for r in imd))
    return row | metrics


def switching(space, point, plant, requirements, options=DEFAULT_OPTIONS, *, measurements=DEFAULT_TESTS):
    """Use a test reference path, not a claim about the eventual input circuit."""
    options = replace(options, backend="cpu", harmonics=max(1500, options.harmonics))
    target = requirements.target_frequency_hz or np.mean(requirements.idle_frequency_range_hz)
    row = dict.fromkeys(("idle_hz", "thd_db", "imd_db", "carrier_error", "min_rate_hz", "max_gap_s"), np.nan)
    row.update(status="unresolved", startup="untested", clip_positive="untested", clip_negative="untested")
    row.update(order=space.order, uncontrollable=None, unobservable=None, dc_nullity=None, free_offsets=None)
    try:
        amp = space.amplifier(point, plant)
        # External load states participate in the dynamics, not the design order.
        row.update(amp.minimality()._asdict(), order=space.order)
        bench = amp.at_idle(target_frequency_hz=target, options=options)
        idle, = bench.branches
        row["idle_hz"] = idle.refined_frequency_hz.item()
    except _FAILURES as exc:
        row["status"] = f"unresolved: {exc}"
        return row
    speaker = plant is not None and plant.speaker is not None
    try:
        row.update(distortion(bench, measurements, speaker=speaker))
    except _FAILURES as exc:
        row["status"] = f"unresolved: {exc}"
    row.update(recovery(amp, idle, options, speaker=speaker))
    return row
