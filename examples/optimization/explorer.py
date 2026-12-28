"""Read-only study explorer. Run with: marimo run examples/optimization/explorer.py"""
import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt

    from socd.opt import Run

    return Path, Run, mo, plt


@app.cell
def _(mo):
    path = mo.ui.text(value="runs/lead", label="Run directory", full_width=True)
    refresh = mo.ui.run_button(label="Refresh")
    mo.vstack([mo.md("# Feedback search"), path, refresh])
    return path, refresh


@app.cell
def _(Path, Run, mo, path, refresh):
    _ = refresh.value
    mo.stop(not (Path(path.value) / "study.json").is_file(), mo.md("Enter a saved study directory."))
    run = Run.open(path.value)
    _s = run.status()
    front = run.pareto()
    mo.md(f"**{_s['state']}** · {_s['evaluations']:,} / {_s['total']:,} screened · "
          f"{len(front)} saved front members")
    return front, run


@app.cell
def _(front, mo, run):
    mo.stop(not front, mo.md("No feasible front saved yet."))
    _names = list(run.study.problem.scales)
    x = mo.ui.dropdown(_names, value=_names[0], label="X")
    y = mo.ui.dropdown(_names, value=_names[-1], label="Y")
    table = mo.ui.table([{"id": c.id, **c.metrics} for c in front], selection="single")
    mo.vstack([mo.md("## Screen estimates · select a row to inspect it"), mo.hstack([x, y]), table])
    return table, x, y


@app.cell
def _(front, mo, plt, run, table, x, y):
    _fig, _ax = plt.subplots(layout="constrained")
    for _job in run.study.jobs:
        _rows = [c.metrics for c in front if c.id.split(":")[0] == _job]
        _ax.scatter([r[x.value] for r in _rows], [r[y.value] for r in _rows], label=_job)
    _ax.set(xlabel=x.value, ylabel=y.value)
    _ax.legend()
    _detail = "Select a design above."
    if table.value:
        _selected = run.candidate(table.value[0]["id"])
        _ax.scatter(_selected.metrics[x.value], _selected.metrics[y.value], s=150,
                    facecolors="none", edgecolors="black")
        _detail = mo.ui.table([_selected.parameters], selection=None)
    mo.vstack([_fig, _detail])


@app.cell
def _(mo, run):
    _rows = [{"id": c.id, **row} for c in run.finalists() for row in c.switching]
    mo.vstack([mo.md("## Switching simulations · not hardware measurements"),
               mo.ui.table(_rows, selection=None) if _rows else mo.md("No switching tests saved.")])


if __name__ == "__main__":
    app.run()
