# Executable examples

Use Python 3.13. At the repository root:

```sh
uv sync --locked --extra opt --extra plot
source .venv/bin/activate
```

1. **Understand a loop.** Run `socd sim examples/simulation/loop.py` for the
   historical feedback model, or `socd sim examples/simulation/modes.py` for
   the [Ncore reconstruction](../docs/putzeys-validation.md). Then add
   `--range .1 .9 --target-hz 500000 --plot sweep.svg` to inspect the wanted
   mode. The reconstruction is a fit, not an NC1200 circuit. Run
   `python examples/simulation/amplifier.py` for driven distortion.
2. **Search for a design.** Copy [lead.py](optimization/lead.py), edit its
   bounds and preview it with `socd opt describe examples/optimization/lead.py`.
   Run `socd opt run examples/optimization/lead.py` once. Monitor with
   `socd opt watch runs/lead` and resume with `socd opt resume runs/lead`.
3. **Inspect a design.** List IDs with `socd opt pareto runs/lead` and run
   `python examples/optimization/inspect_run.py runs/lead` (optionally
   `--id ID`) to reconstruct and reanalyze a candidate. For the interactive
   read-only explorer:

```sh
uv run --locked --extra opt --extra plot --with marimo marimo run examples/optimization/explorer.py
```

The explorer reads saved results; it never launches a search. Marimo isn't a
library dependency. Only execute Python files you trust. See the [CLI guide](../docs/cli.md)
for the file format and [experiments](../experiments/) for research rather than tutorials.

## Studies

- `socd opt run examples/studies/convergence.py` compares cumulative budgets
  for two methods across two seeds. Inspect with `socd opt report runs/convergence`.
- `socd opt run examples/studies/load_sensitivity.py` searches two independent
  feedback paths across three loads. It trades distortion against idle-frequency
  spread. Use `socd opt pareto runs/load_sensitivity` for designs and estimates.
