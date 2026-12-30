"""The socd console script. Only explicit run, describe and sim commands execute Python files."""
import argparse
import os
import runpy
import sys
from contextlib import nullcontext
from importlib.util import find_spec
from pathlib import Path
from time import monotonic, sleep

from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

from ._files import output

console = Console(markup=False, highlight=False)


def _load(path, name, types):
    if path.suffix != ".py" or not path.is_file():
        raise ValueError(f"expected a Python file: {path}")
    value = runpy.run_path(str(path)).get(name)
    if not isinstance(value, types):
        expected = "Loop(...) or Amplifier(...)" if name == "model" else "Study(...)"
        raise TypeError(f"{path} must define {name} = {expected}")
    return value


def _sim(args):
    from .sim import Amplifier, Loop, SolverOptions

    if args.row is not None and not args.plot:
        raise ValueError("--row requires a plot destination (--out)")
    if args.force and not args.plot:
        raise ValueError("--force requires a plot destination (--out)")
    if args.plot and not args.plot.suffix:
        args.plot = args.plot.with_suffix(".png")
    if args.plot and args.plot.exists() and not args.force:
        raise ValueError(f"{args.plot} exists; choose another path or use --force")
    model = _load(args.file, "model", (Loop, Amplifier))
    options = SolverOptions(backend=args.backend)
    console.print(str(model), style="bold cyan")
    if args.duty_range or args.target_hz is not None:
        if args.duties:
            raise ValueError("use --duties for mode discovery or --range/--target-hz for characterization")
        result = model.characterize(args.duty_range or (.05, .95), target_frequency_hz=args.target_hz,
                                    options=options)
    else:
        loop = model.loop if isinstance(model, Amplifier) else model
        result = loop.solve(args.duties or .5, options=options)
    console.print(str(result))
    if args.plot:
        from . import plot
        axes = plot.characteristics(result, row=args.row)
        with output(args.plot, force=args.force) as temp:
            axes.flat[0].figure.savefig(temp)
        console.print(f"Saved {args.plot}", style="green", soft_wrap=True)


def _table(*headers):
    return Table(*headers, box=box.SIMPLE, header_style="bold cyan", padding=(0, 1))


def _heading(run, status, rate=0):
    count, total = status["evaluations"], status["total"]
    line = Text(str(run.path), style="bold")
    state = status["state"]
    line.append(f"  {state}", {"running": "cyan", "complete": "green", "stopped": "yellow"}[state])
    line.append(f"  {count:,}/{total:,} screens ({count/total:.1%})  {run.study.options.backend}")
    if rate > 0 and count < total:
        line.append(f"  {rate:.0f} screens/s · screening ETA ~{(total-count)/rate:.0f}s")
    return line


def _dashboard(run, status, rate=0):
    jobs = _table("Search", "Phase", "Screened", "Feasible", "Front", "Screen HV")
    for job, row in status["jobs"].items():
        jobs.add_row(job, row.get("phase", "queued"), f"{row.get('evaluations', 0):,}",
                     f"{row.get('feasible', 0):,}", str(row.get("front", 0)), f"{row.get('hypervolume', 0):.4f}")
    return Group(_heading(run, status, rate), ProgressBar(total=status["total"], completed=status["evaluations"]), jobs)


def _live():
    if not console.is_terminal:
        return nullcontext()
    return Live(console=console, transient=True, auto_refresh=False, redirect_stdout=False, redirect_stderr=False)


def _report(run):
    console.print(_heading(run, run.status()))
    table = _table("Search", "Budget", "Feasible", "Screen HV", "Adaptive", "Switching")
    for r in run.summary():
        table.add_row(r["job"], f"{r['evaluations']:,}", f"{r['feasible']:,}", f"{r['hypervolume']:.4f}",
                      f"{r.get('passed', 0)}/{r.get('rechecked', 0)}",
                      f"{r.get('on_target', 0)}/{r.get('simulated', 0)}")
    table.caption = "Adaptive: passed/tested · Switching: on target/tested"
    console.print(table)
    for key, row in run.switching():
        console.print(f"{key} · checkpoint {row['checkpoint']} · plant {row['plant']}: {row['status']}",
                      style="bold cyan")
        console.print(f"  simulated THD {row['thd_db']:.2f} dB, IMD {row['imd_db']:.2f} dB\n"
                      f"  startup {row['startup']}, clips + {row['clip_positive']} / - {row['clip_negative']}")


def _estimate(label, estimate):
    line = Text(f"{label} · ", style="bold")
    if estimate.feasible:
        line.append("feasible", "green")
    else:
        line.append("REJECTED: " + ", ".join(estimate.failures), "red")
    console.print(line)
    console.print("  " + "  ".join(f"{k}={v:.6g}" for k, v in estimate.objectives.items()))


def _opt(args):
    from .opt import Resources, Run, Study

    action = args.action
    if action == "workbench":
        if any(find_spec(package) is None for package in ("marimo", "matplotlib", "pymoo")):
            raise ValueError("install socd[workbench] or run uv sync --extra workbench")
        notebook = Path(__file__).parent / "opt" / "workbench.py"
        command = [sys.executable, "-m", "marimo", "run", "--token", str(notebook)]
        if args.directory:
            Run.open(args.directory)
            command.extend(["--", "--directory", str(args.directory.absolute())])
        return os.execv(sys.executable, command)
    if action == "methods":
        from .opt.study import METHOD_GUIDE

        table = _table("Method", "How it chooses the next designs")
        for name, description in METHOD_GUIDE.items():
            table.add_row(name, description)
        console.print(table)
        console.print("Same seed and population: all methods start with the same Sobol batch.")
        return
    if action == "runs":
        manifests = sorted(args.directory.glob("*/study.json"))
        if not manifests:
            print(f"No saved studies under {args.directory}. Start one with socd opt run STUDY.py.")
        for path in manifests:
            try:
                run = Run.open(path.parent)
                console.print(_heading(run, run.status()))
            except (OSError, ValueError, TypeError, KeyError) as exc:
                print(f"Skipping {path.parent}: {exc}", file=sys.stderr)
        return
    if action == "compare":
        if len(args.directories) < 2:
            raise ValueError("compare requires at least two run directories")
        runs = [Run.open(p) for p in args.directories]
        if any(r.study.problem != runs[0].study.problem for r in runs):
            print("Different search problems: check objectives, scales and conditions before comparing.")
        for run in runs:
            _report(run)
        return
    last = -float("inf")
    start = baseline = None

    def progress(run):
        nonlocal last, start, baseline
        now = monotonic()
        if now - last < (0.2 if live else 2):
            return
        status = run.status()
        if start is None:
            start, baseline = now, status["evaluations"]
        rate = (status["evaluations"] - baseline) / (now - start) if now > start else 0
        if live:
            live.update(_dashboard(run, status, rate), refresh=True)
        else:
            console.print(_heading(run, status, rate), soft_wrap=True)
        last = now

    def scheduling(study):
        if args.workers is not None or not study.switching:
            return {"workers": args.workers}
        slots = os.process_cpu_count() or 1
        cuda = (getattr(args, 'backend', None) or study.options.backend) == 'cuda'
        return {"resources": Resources(slots, min(4, slots) if cuda else 0)}

    if action in ("run", "describe"):
        study = _load(args.file, "study", Study)
        console.rule("Study plan", style="cyan")
        console.print(study.describe(), soft_wrap=not console.is_terminal)
        if action == "describe":
            return
        directory = args.out or Path("runs") / args.file.stem
        confirmation = None
        if args.overwrite:
            previous = Run.open(directory)
            if previous.status()["state"] == "running":
                raise ValueError(f"{directory} already has a writer")
            console.print(f"Replace {directory}? The old study moves to {directory.parent / '.replaced'}/.",
                          style="bold yellow")
            try:
                confirmation = input(f"Type {directory.name!r} to confirm: ")
            except EOFError as exc:
                raise ValueError("overwrite cancelled") from exc
        console.print(f"Monitor: socd opt watch {directory}", style="bold cyan", soft_wrap=True)
        with _live() as live:
            run = study.run(directory, backend=args.backend, **scheduling(study), progress=progress,
                            overwrite=confirmation)
    else:
        run = Run.open(args.directory)
        if action == "resume":
            with _live() as live:
                run.resume(**scheduling(run.study), progress=progress)
        elif action == "pareto":
            front = run.pareto()
            if not front:
                console.print("No feasible designs saved yet.")
                return
            table = _table("Candidate", *front[0].metrics)
            for c in front:
                table.add_row(c.id, *(f"{value:.5g}" for value in c.metrics.values()))
            console.print(table)
            return
        elif action == "adaptive":
            for c in run.rechecks():
                _estimate(c.id, c.adaptive)
            return
        elif action == "candidate":
            c = run.candidate(args.id)
            console.print(c.id, style="bold cyan")
            console.print("Parameters", c.parameters)
            _estimate("Screen", c.screen)
            if c.adaptive is not None:
                _estimate("Adaptive", c.adaptive)
            for row in c.switching:
                console.print("Switching", row)
            return
        elif action in ("status", "watch"):
            status = run.status()
            if action == "watch" and status["state"] == "running":
                with _live() as live:
                    while status["state"] == "running":
                        if live:
                            live.update(_dashboard(run, status), refresh=True)
                        else:
                            console.print(_dashboard(run, status))
                        sleep(2)
                        status = run.status()
            console.print(_dashboard(run, status))
            return
    _report(run)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="socd", description="Self-oscillating Class-D amplifier design")
    commands = parser.add_subparsers(dest="command", required=True)
    sim = commands.add_parser("sim", help="analyze a Loop or Amplifier defined in a trusted Python file")
    sim.add_argument("file", type=Path, help="Python file defining model")
    sim.add_argument("--duties", type=float, nargs="+", help="find modes at these duties (default: idle)")
    sim.add_argument("--range", dest="duty_range", nargs=2, type=float, metavar=("LOW", "HIGH"),
                     help="characterize a duty interval instead of listing modes")
    sim.add_argument("--target-hz", type=float, help="characterize the mode nearest this idle frequency")
    sim.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    sim.add_argument("--out", "--plot", dest="plot", type=Path, help="save a figure, e.g. sweep.svg")
    sim.add_argument("--force", action="store_true", help="replace an existing plot")
    sim.add_argument("--row", type=int, help="circuit to plot for a batch")
    opt = commands.add_parser("opt", help="run, monitor and inspect optimization studies")
    actions = opt.add_subparsers(dest="action", required=True)
    for name, help_text in (
        ("workbench", "open the local marimo workbench, optionally on a saved run"),
        ("methods", "explain the search algorithms"),
        ("describe", "preview a trusted Python study file"), ("run", "execute a trusted Python study file"),
        ("resume", "continue from saved data"), ("runs", "list run directories"),
        ("status", "show saved progress"), ("watch", "follow progress until the writer stops"),
        ("report", "show completed checkpoints and switching results"), ("candidate", "inspect a candidate ID"),
        ("adaptive", "show adaptive rechecks including failed designs"),
        ("pareto", "list nondominated screen candidates and their IDs"),
        ("compare", "show multiple reports together"),
    ):
        p = actions.add_parser(name, help=help_text)
        if name == "methods":
            continue
        if name == "workbench":
            p.add_argument("directory", type=Path, nargs="?", help="saved study to monitor")
        elif name in ("describe", "run"):
            p.add_argument("file", type=Path, help="Python file defining study")
        elif name == "compare":
            p.add_argument("directories", type=Path, nargs="+")
        elif name == "runs":
            p.add_argument("directory", type=Path, nargs="?", default=Path("runs"))
        else:
            p.add_argument("directory", type=Path)
        if name == "candidate":
            p.add_argument("id", help="method-seed:generation:row from pareto, adaptive or report")
        if name == "run":
            p.add_argument("--out", type=Path, help="run directory (default: runs/<file stem>)")
            p.add_argument("--overwrite", action="store_true", help="confirm and archive an existing study first")
            p.add_argument("--backend", choices=("cpu", "cuda"))
        if name in ("run", "resume"):
            p.add_argument("--workers", type=int, help="CPU slots for scans and switching, or concurrent CUDA searches")
    args = parser.parse_args(argv)
    try:
        if args.command == "sim":
            _sim(args)
        else:
            _opt(args)
    except KeyboardInterrupt:
        return 130
    except ModuleNotFoundError as exc:
        extra = {"matplotlib": "plot", "cupy": "cuda", "cma": "opt", "moocore": "opt", "pymoo": "opt"}.get(exc.name)
        if not extra:
            raise
        parser.error(f"install socd[{extra}] or run uv sync --extra {extra}")
    except FileExistsError as exc:
        if not exc.filename:
            parser.error(str(exc))
        parser.error(f"{exc.filename} exists; choose another --out, use --overwrite, or use socd opt resume {exc.filename}")
    except (OSError, ValueError, TypeError, RuntimeError, ImportError, ArithmeticError) as exc:
        parser.error(str(exc))
