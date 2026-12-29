"""CPU switching checks on one feedback design and one physical plant."""
from dataclasses import replace

import numpy as np

from socd.sim import TransientStatus

from .screen import DEFAULT_OPTIONS, DEFAULT_TESTS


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
        # Keep capture diagnostics independent of the steady-state distortion check.
        clip = [[(0., 0.), (.5e-3, sign*2.), (1e-3, 0.)] for sign in (1, -1)]
        tests = [("rest", ["startup"], [0.]), ("target", ["clip_positive", "clip_negative"], clip)]
        for initial, names, schedules in tests:
            # Slow driver modes can take several milliseconds to settle from rest.
            duration = .03 if plant.speaker and initial == "rest" else .003
            check = amp.recovery(idle, schedules, initial=initial, duration=duration, options=options)
            for i, name in enumerate(names):
                if check.status[i] == TransientStatus.OK:
                    row[name] = "recovered" if check.recovered[i] else "timeout"
                else:
                    row[name] = TransientStatus(check.status[i]).name.lower()

        # Match the screen's *output* amplitudes using the averaged input response.
        frequencies = [f for f, _ in measurements.thd] + list(measurements.imd_tones)
        gain = np.abs(bench.response(frequencies))
        if not np.all(np.isfinite(gain) & (gain > 0)):
            return row
        measure = {"bandwidth_hz": measurements.bandwidth_hz}
        if plant.speaker:
            # Reduce spectral leakage from the driver's low-frequency ring-down.
            measure["cycles"] = 16
        thd = [bench.distortion(f, a/gain[i], **measure) for i, (f, a) in enumerate(measurements.thd)]
        imd = [bench.imd(measurements.imd_tones, a/gain[-2:], **measure) for a in measurements.imd_levels]
        errors = [abs(r.amplitudes[0]/a - 1) for r, (_, a) in zip(thd, measurements.thd, strict=True)]
        errors.extend(abs(r.amplitudes[:2]/a - 1).max() for r, a in zip(imd, measurements.imd_levels, strict=True))
        row.update(carrier_error=np.max(errors), min_rate_hz=np.min([r.switching_frequency_hz for r in thd+imd]),
                   max_gap_s=np.max([r.max_switching_gap_s for r in thd+imd]))
        # Reject obvious off-mode results, not a proof of lock for arbitrary stimuli.
        if not (row["carrier_error"] <= .01 and row["min_rate_hz"] > row["idle_hz"]/2
                and row["max_gap_s"] < 5/row["idle_hz"]):
            row["status"] = "off_target"
        elif np.isfinite([r.thd_db for r in thd] + [r.imd_db for r in imd]).all():
            row.update(status="ok", thd_db=max(r.thd_db for r in thd), imd_db=max(r.imd_db for r in imd))
    except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
        row["status"] = f"unresolved: {exc}"
    return row
