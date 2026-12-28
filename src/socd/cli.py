"""The socd console script. Only explicit run, describe and sim commands execute Python files."""
import argparse
import runpy
from pathlib import Path
from time import monotonic, sleep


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

    model = _load(args.file, "model", (Loop, Amplifier))
    options = SolverOptions(backend=args.backend)
    print(model)
    if args.duty_range or args.target_hz is not None:
        if args.duties:
            raise ValueError("use --duties for mode discovery or --range/--target-hz for characterization")
        result = model.characterize(args.duty_range or (.05, .95), target_frequency_hz=args.target_hz,
                                    options=options)
    else:
        loop = model.loop if isinstance(model, Amplifier) else model
        result = loop.solve(args.duties or .5, options=options)
    print(result)
    if args.plot:
        from . import plot
        axes = plot.characteristics(result, row=args.row)
        axes.flat[0].figure.savefig(args.plot)


def _status(run, *, detail=True):
    s = run.status()
    count, total = s["evaluations"], s["total"]
    print(f"{run.path}  {s['state']}  {count:,}/{total:,} screens ({count/total:.1%})  {run.study.options.backend}",
          flush=True)
    if detail:
        for job, row in s["jobs"].items():
            print(f"  {job:18} {row.get('phase', 'queued'):10}  {row.get('evaluations', 0):>7,} screened"
                  f"  {row.get('feasible', 0):>7,} feasible  HV {row.get('hypervolume', 0):.4f}", flush=True)
    return s["state"]


def _report(run):
    _status(run, detail=False)
    print("  Search             Budget  Feasible   Screen HV   Adaptive passed/tested   Switching on-mode/tested")
    for r in run.summary():
        print(f"  {r['job']:17} {r['evaluations']:>7} {r['feasible']:>9} {float(r['hypervolume']):11.4f}"
              f"   {r.get('passed', 0)}/{r.get('rechecked', 0)}                     "
              f"{r.get('on_target', 0)}/{r.get('simulated', 0)}")
    for c in run.finalists():
        for row in c.switching:
            print(f"  {c.id} plant {row['plant']}: {row['status']}, simulated "
                  f"THD {float(row['thd_db']):.2f} dB, IMD {float(row['imd_db']):.2f} dB; "
                  f"startup {row['startup']}, clips + {row['clip_positive']} / - {row['clip_negative']}")


def _opt(args):
    from .opt import Run, Study

    action = args.action
    if action == "runs":
        manifests = sorted(args.directory.glob("*/study.json"))
        if not manifests:
            print(f"No saved studies under {args.directory}. Start one with socd opt run STUDY.py.")
        for path in manifests:
            _status(Run.open(path.parent), detail=False)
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
        if monotonic() - last >= 2:
            if start is None:
                start, baseline = monotonic(), run.status()["evaluations"]
            else:
                state = run.status()
                rate = (state["evaluations"] - baseline) / (monotonic() - start)
                if rate > 0 and state["evaluations"] < state["total"]:
                    eta = (state["total"] - state["evaluations"]) / rate
                    print(f"{rate:.0f} screens/s · screening ETA ~{eta:.0f}s", end="  ")
            _status(run, detail=False)
            last = monotonic()

    if action in ("run", "describe"):
        study = _load(args.file, "study", Study)
        space = study.problem.space
        print(space.describe() if hasattr(space, "describe") else space)
        print(f"Searches: {len(study.jobs)}; {study.evaluations:,} screens; "
              f"per checkpoint: up to {study.verify} adaptive, {study.simulate} switching")
        if action == "describe":
            return
        directory = args.out or Path("runs") / args.file.stem
        print(f"Run: {directory}  |  socd opt watch {directory}", flush=True)
        run = study.run(directory, backend=args.backend, workers=args.workers, progress=progress)
    else:
        run = Run.open(args.directory)
        if action == "resume":
            run.resume(workers=args.workers, progress=progress)
        elif action == "pareto":
            for c in run.pareto():
                print(c.id, *(f"{key}={value:.5g}" for key, value in c.metrics.items()))
            return
        elif action == "candidate":
            c = run.candidate(args.id)
            print(c.id, "parameters", c.parameters, "estimates", c.metrics, sep="\n")
            for row in c.switching:
                print(row)
            return
        elif action in ("status", "watch"):
            while _status(run) == "running" and action == "watch":
                sleep(2)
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
    sim.add_argument("--plot", type=Path, help="save the computed curves, e.g. sweep.svg")
    sim.add_argument("--row", type=int, help="circuit to plot for a batch")
    opt = commands.add_parser("opt", help="run, monitor and inspect optimization studies")
    actions = opt.add_subparsers(dest="action", required=True)
    for name, help_text in (
        ("describe", "preview a trusted Python study file"), ("run", "execute a trusted Python study file"),
        ("resume", "continue from saved data"), ("runs", "list run directories"),
        ("status", "show saved progress"), ("watch", "follow progress until the writer stops"),
        ("report", "show completed checkpoints and switching results"), ("candidate", "inspect a candidate ID"),
        ("pareto", "list nondominated screen candidates and their IDs"),
        ("compare", "show multiple reports together"),
    ):
        p = actions.add_parser(name, help=help_text)
        if name in ("describe", "run"):
            p.add_argument("file", type=Path, help="Python file defining study")
        elif name == "compare":
            p.add_argument("directories", type=Path, nargs="+")
        elif name == "runs":
            p.add_argument("directory", type=Path, nargs="?", default=Path("runs"))
        else:
            p.add_argument("directory", type=Path)
        if name == "candidate":
            p.add_argument("id")
        if name == "run":
            p.add_argument("--out", type=Path, help="new run directory (default: runs/<file stem>)")
            p.add_argument("--backend", choices=("cpu", "cuda"))
        if name in ("run", "resume"):
            p.add_argument("--workers", type=int, help="concurrent searches (CUDA: 4, CPU: 1)")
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
        parser.error(f"{exc.filename} already exists; choose another directory or use socd opt resume")
    except (OSError, ValueError, TypeError, RuntimeError, ImportError, ArithmeticError) as exc:
        parser.error(str(exc))
