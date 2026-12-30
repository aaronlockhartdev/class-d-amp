"""Configure, monitor and analyze local studies with `socd opt workbench [DIR]`."""
import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    from collections import Counter
    from dataclasses import replace
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt

    from socd.opt import (
        Measurements,
        Objective,
        Plant,
        Problem,
        Requirements,
        Run,
        Space,
        Study,
    )
    from socd.opt.study import METHOD_GUIDE

    return METHOD_GUIDE, Counter, Measurements, Objective, Path, Plant, Problem, Requirements, Run, Space, Study, mo, plt, replace


@app.cell
def _(mo):
    def tip(control, explanation):
        help_icon = mo.ui.button(label="ⓘ", tooltip=explanation)
        return mo.hstack([control, help_icon], justify="start", align="center", gap=.25)

    def fields(*items):
        pairs = [item.style({"width": "fit-content"}) for item in items]
        return mo.hstack(pairs, wrap=True, align="center", gap=1)

    def section(title, row, *details):
        return mo.vstack([mo.md(f"### {title}"), row, *details], gap=0)

    return fields, section, tip


@app.cell
def _(Path, mo):
    _initial = mo.cli_args().get("directory")
    source = mo.ui.radio(["New or custom path", "Saved runs"], inline=True,
                         value="Saved runs" if _initial else "New or custom path", label="Run source")
    _n = 1
    while (_path := Path(f"runs/trial-{_n:02d}")).exists() or _path.is_symlink():
        _n += 1
    directory = mo.ui.text(value=str(_path), placeholder="runs/my-study", label="Run directory")
    tab = mo.ui.tabs({"Configure": "", "Monitor": "", "Analyze": ""}, value="Monitor" if _initial else "Configure")
    mo.vstack([mo.md("# Feedback experiments"), source])
    return directory, source, tab


@app.cell
def _(Path, directory, mo, source, tab):
    saved = None
    if source.value == "Saved runs":
        _paths = {p.parent.absolute(): str(p.parent) for p in Path("runs").glob("*/study.json")}
        _initial = mo.cli_args().get("directory")
        if _initial:
            _paths.setdefault(Path(_initial), _initial)
        _options = sorted(_paths.values())
        if _options:
            _preferred = Path(_initial or directory.value.strip()).absolute()
            saved = mo.ui.dropdown(_options, value=_paths.get(_preferred, _options[0]),
                                   searchable=True, allow_select_none=False, label="Saved run")
        _picker = saved if saved is not None else mo.md("No studies in `runs/`. Choose **New or custom path**.")
    else:
        _picker = directory
    mo.vstack([_picker, tab])
    return (saved,)


@app.cell
def _(Path, directory, mo, saved, source, tab):
    mo.stop(source.value == "Saved runs" and saved is None)
    _value = saved.value if saved is not None else directory.value.strip()
    mo.stop(not _value, mo.md("Enter a run directory, for example `runs/my-study`."))
    try:
        path = Path(_value).expanduser()
    except RuntimeError:
        mo.stop(True, mo.md("**Run directory:** use a valid home directory or an explicit path."))
    _info = [mo.plain_text(f"Run directory: {path.absolute()}")]
    if tab.value == "Configure" and (path / "study.json").is_file():
        _info.append(mo.md("**This study already exists.** Use **Monitor** for the saved plan or **Analyze** for results. "
                           "The settings below are for a new study."))
    mo.vstack(_info)
    return (path,)


@app.cell
def _(METHOD_GUIDE, fields, mo, section, tip):
    methods = mo.ui.dictionary({
        name: mo.ui.checkbox(value=name in ("sobol", "nsga2"), label=name) for name in METHOD_GUIDE
    })
    basic = mo.ui.dictionary({
        "order": mo.ui.dropdown(list(range(3, 13)), value=3, label="Loop order"),
        "feedback": mo.ui.dropdown(["voltage", "mixed"], value="voltage", label="Feedback"),
        "loads": mo.ui.text("4", placeholder="4, 8", label="Loads (Ω)"),
        "modulation": mo.ui.slider(1, 99, step=1, value=80, show_value=True, label="Modulation depth (%)"),
        "objectives": mo.ui.dropdown(["Distortion and gain", "Standard objectives"], value="Distortion and gain",
                                     label="Objectives"),
        "seeds": mo.ui.text("229", placeholder="229, 230", label="Seeds"),
        "budgets": mo.ui.text("32, 64", placeholder="32, 64", label="Checkpoints (screens)"),
        "adaptive": mo.ui.number(0, step=1, value=2, label="Adaptive rechecks"),
        "switching": mo.ui.number(0, step=1, value=1, label="Switching tests"),
    })
    _guide = "\n".join(f"- **{name}**: {description}" for name, description in METHOD_GUIDE.items())
    controls = mo.vstack([
        section("Controller and loads", fields(
            tip(basic["order"], "Includes two output filter states."),
            tip(basic["feedback"], "Mixed adds current and bridge feedback."),
            tip(basic["loads"], "Comma-separated; first load is nominal."),
            tip(basic["modulation"], "Peak bridge voltage as a percentage of full scale; 80% requires 10–90% duty."),
        )),
        section("Methods", fields(*(methods[name] for name in METHOD_GUIDE)),
                mo.accordion({"Compare methods": mo.md(_guide)})),
        section("Search settings", fields(basic["objectives"], basic["seeds"], basic["budgets"]),
                mo.md("The last checkpoint sets the total screens per search. Earlier ones add progress reports and optional checks."),
                mo.accordion({"How search settings work": mo.md("""
                    **Objectives.** Distortion and gain compares worst distortion against the targets and
                    maximizes audio gain. Standard objectives separate THD, IMD, gain, ripple and stable
                    modulation, plus idle frequency spread for multiple loads.

                    **Seeds.** Enter comma-separated integers. Each method runs once per seed.
                    Methods with the same seed share their first population.

                    **Checkpoints** tell each search when to report results and run any verification
                    you enabled. One screen is a quick evaluation of one design across all loads.

                    With `32, 64`, the search screens 32 designs, checks the best so far, then screens
                    32 more and checks again. The last number sets the total: **64 designs per search**.
                    Enter `64` alone to check only at the end. Both settings screen the same number of
                    designs, but the extra checkpoint can cost more verification time.

                    Use increasing multiples of **Population** (16 by default).
                """)})),
        section("Verification per checkpoint", fields(basic["adaptive"], basic["switching"]),
                mo.accordion({"What gets verified?": mo.md("""
                    **Adaptive rechecks** set the maximum number of promising designs to recheck
                    with a finer solver at each checkpoint, for each search.

                    **Switching tests** select up to this many designs that passed the recheck.
                    Each one is tested on every load for distortion, startup and clipping recovery.
                    Set both counts to zero for screening only.
                """)})),
    ])
    return basic, controls, methods


@app.cell
def _(Measurements, Plant, Requirements, fields, mo, section, tip):
    _plant, _limits, _tests = Plant(), Requirements(), Measurements()
    advanced = mo.ui.dictionary({
        "population": mo.ui.dropdown([16, 32, 64, 128, 256, 512, 1024], value=16, label="Population"),
        "reference": mo.ui.dropdown(["error", "comparator"], value="error", label="Reference"),
        "inductance": mo.ui.number(.1, step=.1, value=_plant.inductance_h*1e6, label="Inductance (µH)"),
        "capacitance": mo.ui.number(1, step=1, value=_plant.capacitance_f*1e9, label="Capacitance (nF)"),
        "delay": mo.ui.number(0, step=1, value=_plant.delay_s*1e9, label="Delay (ns)"),
        "optimize_delay": mo.ui.switch(label="Optimize propagation delay"),
        "min_delay": mo.ui.number(1, step=1, value=50, label="Minimum nominal delay (ns)"),
        "idle": mo.ui.range_slider(10, 1000, step=5, value=[f/1000 for f in _limits.idle_frequency_range_hz],
                                   show_value=True, label="Idle frequency (kHz)"),
        "radius": mo.ui.number(.01, 1, step=.01, value=_limits.max_spectral_radius, label="Max spectral radius"),
        "thd": mo.ui.number(value=_tests.thd_target_db, label="THD target (dB)"),
        "imd": mo.ui.number(value=_tests.imd_target_db, label="IMD target (dB)"),
    })
    extras = mo.vstack([
        mo.md("## Advanced options"),
        mo.md("Your settings stay in effect when you hide these controls."),
        section("Population and input", fields(
            tip(advanced["population"], "Designs per generation. Checkpoints must be multiples of this size."),
            tip(advanced["reference"], "Where the input signal enters the loop."),
        )),
        section("Output stage", fields(advanced["inductance"], advanced["capacitance"], advanced["delay"])),
        section("Propagation delay", fields(advanced["optimize_delay"], advanced["min_delay"]),
                mo.md("When enabled, replace fixed delay with a search from this minimum. "
                      "Check ±5% on the first load and nominal and +5% with no load.")),
        section("Operating limits", fields(
            tip(advanced["idle"], "Switching frequency at 50% duty."),
            tip(advanced["radius"], "Lower limits require faster decay."),
        )),
        section("Distortion targets", fields(advanced["thd"], advanced["imd"]),
                mo.accordion({"How distortion targets work": mo.md("""
                    **THD** measures harmonic distortion with a single tone.
                    **IMD** measures intermodulation with two tones. More negative targets are stricter.
                """)})),
    ])
    return advanced, extras


@app.cell
def _(controls, mo, tab):
    mo.stop(tab.value != "Configure")
    show_advanced = mo.ui.switch(label="Show advanced options")
    mo.vstack([mo.md("## Study setup"),
               mo.md("Separate multiple loads, seeds or checkpoints with commas. Press **Enter** or leave a text field to apply it."),
               controls, show_advanced])
    return (show_advanced,)


@app.cell
def _(extras, mo, show_advanced):
    mo.stop(not show_advanced.value)
    mo.vstack([extras])


@app.cell
def _(Measurements, Objective, Plant, Problem, Requirements, Space, Study, advanced, basic, methods, mo, tab):
    mo.stop(tab.value != "Configure")
    _b, _a = basic.value, advanced.value
    _methods = [name for name, selected in methods.value.items() if selected]
    def _require(condition, message):
        if not condition:
            mo.stop(True, mo.md(message).callout(kind="warn"))

    def _values(key, convert, message):
        try:
            return [convert(v) for v in _b[key].split(",")]
        except ValueError:
            _require(False, message)

    _require(_methods, "**Methods:** choose at least one search method.")
    _require(None not in _b.values(), "Fill in the missing study setting. Use **0** to skip a verification stage.")
    _require(None not in _a.values(), "Open **Show advanced options** and fill in the missing value.")
    _loads = _values("loads", float, "**Loads:** enter resistances in ohms, for example `4, 8`.")
    _require(all(0 < r < float("inf") for r in _loads) and len(set(_loads)) == len(_loads),
             "**Loads:** use distinct positive resistances, for example `4, 8`.")
    _seeds = _values("seeds", int, "**Seeds:** enter whole numbers, for example `229, 230`.")
    _require(min(_seeds) >= 0 and len(set(_seeds)) == len(_seeds), "**Seeds:** use distinct nonnegative integers.")
    _pop = _a["population"]
    _hint = (f"**Checkpoints:** use increasing multiples of the population ({_pop}), "
             f"for example `{_pop}, {2*_pop}`. Change **Population** under **Show advanced options**.")
    _budgets = _values("budgets", int, _hint)
    _require(_budgets == sorted(set(_budgets)) and _budgets[0] > 0 and all(n % _pop == 0 for n in _budgets), _hint)
    _require(_b["switching"] <= _b["adaptive"],
             "**Switching tests** cannot exceed **Adaptive rechecks**. Set both to zero for screening only.")
    _require(_a["idle"][0] < _a["idle"][1], "**Idle frequency:** choose two different limits in advanced options.")
    _goals = [Objective("distortion_db", -40, 50), Objective("audio_gain_db", 65, 15)]
    try:
        _problem = Problem(
            Space(_b["order"], _b["feedback"], _a["reference"]),
            _goals if _b["objectives"] == "Distortion and gain" else None,
            requirements=Requirements(idle_frequency_range_hz=[v*1000 for v in _a["idle"]],
                                      max_spectral_radius=_a["radius"]).with_modulation(_b["modulation"]/100),
            measurements=Measurements(thd_target_db=_a["thd"], imd_target_db=_a["imd"]),
            plants=[Plant(r, _a["inductance"]/1e6, _a["capacitance"]/1e9, _a["delay"]/1e9) for r in _loads],
        )
        if _a["optimize_delay"]:
            _problem = _problem.with_delay(_a["min_delay"]/1e9)
        study = Study(_problem, methods=_methods, seeds=_seeds, population=_a["population"], budgets=_budgets,
                      adaptive=_b["adaptive"], switching=_b["switching"])
    except ValueError as _error:
        mo.stop(True, mo.plain_text(str(_error)))
    _count = len(study.jobs)
    _searches = f"{_count} {'search' if _count == 1 else 'searches'}"
    _total = f"{_searches} × {study.budgets[-1]:,} screens each = **{study.evaluations:,} CPU screens**"
    _schedule = ", ".join(str(n) for n in study.budgets)
    _left, _right = _problem.requirements.stability_duty_range
    mo.vstack([mo.md("## Review and run"), mo.md(_total),
               mo.md(f"**{_b['modulation']}% modulation** requires steady stability from "
                     f"**{100*_left:g}% to {100*_right:g}% duty**. Distortion tests use separate levels."),
               mo.accordion({f"Preview · checkpoints at {_schedule} screens per search": mo.plain_text(study.describe())})])
    return (study,)


@app.cell
def _(Run, fields, mo, path, study):
    start = mo.ui.run_button(label="Run new study", kind="success",
                             tooltip=f"Screen {study.evaluations:,} designs in a new directory.")
    overwrite = mo.ui.run_button(label="Archive and overwrite", kind="danger",
                                 tooltip="Archive the old study in .replaced/.")
    confirmation = mo.ui.text(label="Confirm run name", debounce=False)
    _panel = start
    if path.exists():
        try:
            _state = Run.open(path).status()["state"]
        except (OSError, ValueError) as _error:
            mo.stop(True, mo.plain_text(str(_error)))
        mo.stop(_state == "running", mo.md("Study in progress. Open **Monitor** to follow it."))
        _panel = mo.vstack([mo.md("Use **Monitor** to resume the saved plan, or start fresh below."),
                            mo.plain_text(f"The old run moves to {path.parent / '.replaced'}/. Type {path.name!r} "
                                          "to replace it with the previewed plan."),
                            fields(confirmation, overwrite)])
    mo.output.replace(_panel)
    return confirmation, overwrite, start


@app.cell
def _(mo):
    def execute(plan, target, action, **kwargs):
        def progress(active):
            status = active.status()
            count = status["evaluations"]
            phases = " · ".join(
                f"{job}: {row['phase']} ({row['feasible']} feasible)"
                for job, row in status["jobs"].items() if row.get("phase") in ("screen", "adaptive", "switching")
            )
            bar.update(increment=count - bar.current, title=f"{target} · {count}/{status['total']} screens",
                       subtitle=phases or "Saving checkpoint")

        with mo.status.progress_bar(total=plan.evaluations, title=f"Preparing {target}", remove_on_exit=True,
                                    show_rate=False, show_eta=False) as bar:
            return action(progress=progress, **kwargs)

    return (execute,)


@app.cell
def _(confirmation, execute, mo, overwrite, path, start, study):
    mo.stop(not (start.value or overwrite.value))
    try:
        created = execute(study, path, study.run, directory=path,
                          overwrite=confirmation.value if overwrite.value else None)
    except FileExistsError:
        mo.stop(True, mo.md("This run exists. Choose a new directory or reopen **Configure** to replace it."))
    except (ValueError, OSError, RuntimeError) as _error:
        mo.stop(True, mo.plain_text(str(_error)))
    mo.md("Study complete. Open **Monitor** for the summary or **Analyze** to inspect designs.")
    return (created,)


@app.cell
def _(mo, path, tab):
    mo.stop(tab.value == "Configure")
    mo.stop(not (path / "study.json").is_file(),
            mo.md("No study here yet. Choose **Saved runs** or start a study in **Configure**."))
    refresh = mo.ui.run_button(label="Refresh results")
    resume = mo.ui.run_button(label="Resume saved study",
                              tooltip="Continue with the original settings.")
    _monitor = tab.value == "Monitor"
    mo.vstack([mo.md("## Study progress" if _monitor else "## Compare designs"),
               mo.hstack([refresh, resume], justify="start", wrap=True) if _monitor else refresh])
    return refresh, resume


@app.cell
def _(Run, execute, mo, path, refresh, resume, tab):
    _ = refresh.value
    try:
        run = Run.open(path)
        if tab.value == "Monitor" and resume.value:
            execute(run.study, path, run.resume)
    except (ValueError, OSError, RuntimeError) as _error:
        mo.stop(True, mo.plain_text(str(_error)))
    mo.accordion({"Saved plan": mo.plain_text(run.study.describe())})
    return (run,)


@app.cell
def _(mo, run, tab):
    mo.stop(tab.value != "Monitor")
    _interval = "2s" if run.status()["state"] == "running" else None
    watch = mo.ui.refresh(options=["2s", "5s", "15s"], default_interval=_interval, label="Watch progress")
    mo.vstack([watch,
               mo.md("Only progress refreshes automatically. Use **Refresh results** for new checkpoints.")])
    return (watch,)


@app.cell
def _(mo):
    _hv = "Volume of objective space covered by feasible trade-offs. Higher is better for the same objectives and scales."
    _columns = {
        "search": "Method and seed for one independent search.", "job": "Method and seed for one independent search.",
        "phase": "Current search or verification step.", "generation": "Population number, starting at one.",
        "checkpoint": "Number of populations screened when this test ran.", "method": "Search algorithm.",
        "seed": "Random seed for this search.", "order": "Total loop order including the LC filter.",
        "feedback": "Feedback sensor configuration.", "screened": "Designs screened so far.",
        "evaluations": "Total designs screened through this checkpoint.",
        "feasible": "All constraints satisfied and objectives finite. In the progress table this is a count.",
        "front": "Feasible designs not beaten on all objectives by another design.",
        "screen HV": _hv, "hypervolume": _hv, "adaptive_hv": _hv + " Based on adaptive rechecks.",
        "seconds": "Cumulative screening time in seconds.", "adaptive_seconds": "Seconds spent rechecking designs.",
        "rechecked": "Designs given a higher-resolution estimate.", "passed": "Designs still feasible after rechecking.",
        "simulated": "Designs selected for switching tests.", "on_target": "Designs meeting switching targets across loads.",
        "id": "Original search, generation and row. This ID stays the same at every stage.",
        "adaptive": "Passed the finer recheck. Blank means not rechecked.",
        "switching tests": "Number of saved simulations across checkpoints and loads.",
        "distortion_db": "Worst excess above the THD or IMD target in dB. Negative meets both goals.",
        "audio_gain_db": "Minimum audio loop gain over the required duty range in dB. Higher is better.",
        "thd_db": "Worst single-tone total harmonic distortion in dB. More negative is better.",
        "imd_db": "Worst two-tone intermodulation distortion in dB. More negative is better.",
        "gain_ripple_db": "Variation in DC gain over the required duty range in dB. Lower is better.",
        "stable_modulation": "Largest symmetric stable modulation depth around idle, as a fraction of full scale.",
        "idle_spread_hz": "Difference between the highest and lowest idle frequencies across plants.",
        "stage": "Fast screen or finer adaptive estimate.", "failures": "Failed constraints or nonfinite objectives.",
        "current": "Weight applied to the inductor current feedback signal.",
        "bridge": "Weight applied to the bridge feedback signal.",
        "plant": "Zero-based position in the saved plan's plant list.", "load_ohm": "Test resistance in ohms.",
        "status": "Outcome of the switching distortion measurement, separate from recovery.",
        "startup": "Recovery from rest.", "clip_positive": "Recovery after positive clipping.",
        "clip_negative": "Recovery after negative clipping.", "idle_hz": "Idle switching frequency in hertz.",
        "carrier_error": "Worst fractional tone amplitude error.", "min_rate_hz": "Lowest measured switching rate in hertz.",
        "max_gap_s": "Longest gap between switching events in seconds.",
    }

    def results(rows, *, selection=None):
        headers = {name: _columns[name] for name in rows[0] if name in _columns}
        for name in rows[0]:
            if name.startswith(("pole", "zero")):
                kind = "pole" if name.startswith("pole") else "zero"
                if name.endswith("_hz"):
                    headers[name] = f"Controller {kind} frequency in hertz."
                elif name.endswith("_q"):
                    headers[name] = f"Quality factor of this complex {kind} pair."
        return mo.ui.table(rows, selection=selection, header_tooltip=headers)

    return (results,)


@app.cell
def _(mo, results, run, watch):
    _ = watch.value
    progress = run.status()
    _n, _total = progress["evaluations"], progress["total"]
    _rows = [{"search": job, "phase": row.get("phase", "queued"), "screened": row.get("evaluations", 0),
              "feasible": row.get("feasible", 0), "front": row.get("front", 0),
              "screen HV": row.get("hypervolume", 0)} for job, row in progress["jobs"].items()]
    _title = f"{progress['state'].capitalize()} · {_n/_total:.1%} screened"
    with mo.status.progress_bar(total=_total, title=_title, show_rate=False, show_eta=False) as _bar:
        _bar.update(increment=_n)
    mo.output.append(results(_rows))
    return (progress,)


@app.cell
def _(mo, plt, results, run, tab):
    mo.stop(tab.value != "Monitor")
    _history = run.history()
    mo.stop(not _history, mo.md("No checkpoint yet."))
    _fig, _ax = plt.subplots(layout="constrained")
    for _job in run.study.jobs:
        _rows = [r for r in _history if r["job"] == _job]
        _ax.plot([r["evaluations"] for r in _rows], [r["hypervolume"] for r in _rows], ".-", label=_job)
    _ax.set(xlabel="Screens", ylabel="Screen hypervolume (higher is better)")
    _ax.legend()
    _summary = run.summary()
    mo.vstack([mo.md("## Search comparison"), mo.md("### Convergence"), _fig,
               mo.md("### Checkpoint results"), results(_summary) if _summary else mo.md("Checking candidates…")])


@app.cell
def _(Counter, fields, mo, results, run, tab):
    mo.stop(tab.value != "Analyze")
    front = run.pareto()
    _checks = run.rechecks()
    _switching = [{"id": key, **row} for key, row in run.switching()]
    _counts = Counter(row["id"] for row in _switching)
    _names = list(run.study.problem.scales)
    x = mo.ui.dropdown(_names, value=_names[0], label="X axis")
    y = mo.ui.dropdown(_names, value=_names[-1], label="Y axis")
    _candidates = {c.id: c for c in front + _checks}
    mo.stop(not _candidates, mo.md("No feasible screen designs saved yet."))
    _estimates = {c.id: c.adaptive for c in _checks}
    designs = results([
        {"id": c.id, **c.metrics, "adaptive": _estimates[c.id].feasible if c.id in _estimates else None,
         "switching tests": _counts[c.id]} for c in _candidates.values()
    ], selection="single")
    _rows = [{"id": key, **v.objectives, "failures": ", ".join(v.failures)} for key, v in _estimates.items()]
    mo.vstack([mo.accordion({
        "Adaptive estimates · including rejected designs": results(_rows) if _rows else "None",
        "Switching simulations": results(_switching) if _switching else "None",
    }), mo.md("### Screen estimates"), mo.md("Select a row to inspect a design."), designs,
        mo.md("### Pareto front"), fields(x, y)])
    return designs, front, x, y


@app.cell
def _(designs, front, mo, plt, run, x, y):
    _fig, _ax = plt.subplots(layout="constrained")
    for _job in run.study.jobs:
        _rows = [c.metrics for c in front if c.id.startswith(f"{_job}:")]
        _ax.scatter([r[x.value] for r in _rows], [r[y.value] for r in _rows], label=_job)
    _ax.set(xlabel=x.value, ylabel=y.value)
    _ax.legend()
    if designs.value:
        _point = run.candidate(designs.value[0]["id"])
        _ax.scatter(_point.metrics[x.value], _point.metrics[y.value], s=150, facecolors="none", edgecolors="black")
    mo.as_html(_fig)


@app.cell
def _(designs, fields, mo, results, run):
    mo.stop(not designs.value)
    design = run.candidate(designs.value[0]["id"])
    load = mo.ui.number(2, 16, step=.5, value=6, label="Test load (Ω)")
    check = mo.ui.run_button(label="Evaluate this load",
                             tooltip="Recheck without modifying the study.")
    _rows = [{"stage": stage, **estimate.objectives, "failures": ", ".join(estimate.failures)}
             for stage, estimate in [("screen", design.screen), ("adaptive", design.adaptive)] if estimate]
    mo.vstack([mo.md("## Selected design"), mo.md("### Controller parameters"), results([design.parameters]),
               mo.md("### Estimates"), results(_rows), mo.md("### Switching tests"),
               results(list(design.switching)) if design.switching else mo.md("No switching tests."),
               mo.md("### What if the load changes?"), mo.md("This adaptive estimate never modifies the saved search."),
               fields(load, check)])
    return check, design, load


@app.cell
def _(check, design, load, mo, replace, results, run):
    mo.stop(not check.value or load.value is None)
    _original = run.study.problem
    _goals = [o for o in _original.resolved_objectives if o.metric != "idle_spread_hz"]
    mo.stop(not _goals, mo.md("Idle spread requires more than one load."))
    _trial = replace(_original, objectives=_goals, plants=[replace(_original.plants[0], load_ohm=load.value)])
    _result = _trial.evaluate([design.coordinates], mode="adaptive", options=run.study.options)
    _failed = [k for k, v in _result.constraints.items() if not v[0] <= 0]
    results([{"load_ohm": load.value, "feasible": bool(_result.feasible[0]), "failures": ", ".join(_failed),
              **{k: float(v[0]) for k, v in _result.objectives.items()}}])


if __name__ == "__main__":
    app.run()
