"""Read saved data without importing a study script, CUDA, or a search algorithm."""
import csv
import json
import math
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

from .study import SCORING, Study


def _number(value):
    if not value:
        return None
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def _rows(path):
    if not path.exists():
        return []
    with path.open(newline="") as file:
        return [{k: _number(v) for k, v in row.items()} for row in csv.DictReader(file)]


@dataclass(frozen=True)
class Estimate:
    """Physical objectives and checks for one screen or adaptive evaluation."""
    objectives: dict
    constraints: dict
    diagnostics: dict

    @property
    def failures(self):
        return tuple(k for k, v in self.constraints.items() if not math.isfinite(v) or v > 0) + tuple(
            k for k, v in self.objectives.items() if not math.isfinite(v))

    @property
    def feasible(self):
        return not self.failures


def _estimate(data, i):
    groups = {"objectives": {}, "constraints": {}, "diagnostics": {}}
    for key in data:
        if "/" in key:
            group, name = key.split("/")
            groups[group][name] = data[key][i].item()
    groups["diagnostics"].update(groups["objectives"])
    return Estimate(**groups)


@dataclass(frozen=True)
class Candidate:
    """One design, identified by its original screen row through every stage."""
    id: str
    coordinates: tuple[float, ...]
    metrics: dict[str, float]
    _run: "Run" = field(repr=False)
    _estimate: Estimate | None = field(default=None, repr=False, compare=False)

    @cached_property
    def screen(self):
        # Pareto tables need no checkpoint reads until someone inspects a row.
        return self._estimate or self._run.candidate(self.id)._estimate

    @property
    def feasible(self):
        return self.screen.feasible

    @property
    def constraints(self):
        return self.screen.constraints

    @property
    def diagnostics(self):
        return self.screen.diagnostics

    @property
    def adaptive(self):
        """Latest recheck, including rejected designs."""
        return self._run._adaptive().get(self.id)

    @property
    def switching(self):
        return tuple(row for key, row in self._run.switching() if key == self.id)

    @property
    def parameters(self):
        values = self._run.study.problem.space.values([self.coordinates])
        return {key: float(value[0]) for key, value in values.items()}

    def amplifier(self, plant=0):
        return self._run.study.problem.space.amplifier(self.coordinates, self._run.study.problem.plants[plant])

    def loop(self, plant=0):
        return self.amplifier(plant).loop


@dataclass(frozen=True)
class Run:
    path: Path
    study: Study = field(repr=False)

    _batches: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    @classmethod
    def open(cls, directory):
        path = Path(directory)
        if not (path / "study.json").is_file():
            raise ValueError(f"{path}: no study.json; select a study with socd opt runs")
        try:
            return cls(path, Study._load(path / "study.json"))
        except (KeyError, ValueError, TypeError, AttributeError) as exc:
            raise ValueError(f"{path}: invalid study: {exc}") from exc

    def _latest(self, job):
        path = self.path / job / "progress.json"
        return json.loads(path.read_text()) if path.exists() else {}

    def summary(self):
        """One CSV record per completed budget, seed and method."""
        return _rows(self.path / "summary.csv")

    def history(self):
        return [{"job": job, **row} for job in self.study.jobs
                for row in _rows(self.path / job / "history.csv")]

    def status(self):
        """Count saved screening evaluations once, even across budget extensions."""
        import fcntl

        with (self.path / "study.json").open() as file:
            try:
                fcntl.flock(file, fcntl.LOCK_SH | fcntl.LOCK_NB)
                active = False
            except BlockingIOError:
                active = True
        jobs = {job: self._latest(job) for job in self.study.jobs}
        done = len(self.summary()) == len(jobs) * len(self.study.budgets)
        return {"state": "complete" if done else "running" if active else "stopped",
                "evaluations": sum(row.get("evaluations", 0) for row in jobs.values()),
                "total": self.study.evaluations, "jobs": jobs}

    @contextmanager
    def _writer(self):
        import fcntl

        manifest = self.path / "study.json"
        if self.path.is_symlink() or manifest.is_symlink():
            raise ValueError("refusing to write through a symlink")
        with manifest.open() as file:
            try:
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"{self.path} already has a writer") from exc
            if not os.path.samestat(os.fstat(file.fileno()), manifest.stat()) or Study._load(manifest) != self.study:
                raise ValueError("study changed; reopen it before writing")
            yield file

    def _archive(self, confirmation):
        path = self.path
        if not path.name or confirmation != path.name or path.name in (".", "..", ".replaced"):
            raise ValueError("overwrite cancelled: type the exact run name")
        if Path.cwd().is_relative_to(path.resolve()):
            raise ValueError("cannot replace the current directory or its parents")
        with self._writer():
            backups = path.parent / ".replaced"
            if backups.is_symlink():
                raise ValueError("refusing to archive through a symlink")
            backups.mkdir(exist_ok=True)
            # Reserve a unique destination; never recursively delete a user directory.
            destination = Path(mkdtemp(prefix=f"{path.name}-", dir=backups))
            path.rename(destination)

    def resume(self, *, workers=None, resources=None, progress=None):
        """Replay already saved generations and run only unfinished work."""
        workers = self.study._workers(workers, resources)
        with self._writer() as file:
            if json.load(file).get("scoring") != SCORING:
                raise ValueError("older scoring policy: start a new run instead of resuming")
            self.study._execute(self, workers, progress)
        return self

    def pareto(self):
        """Latest screen front per job. IDs address the original generation and row."""
        result = []
        problem = self.study.problem
        for job in self.study.jobs:
            folder = self.path / job
            for row in _rows(folder / "pareto.csv"):
                key = f"{job}:{row['generation']}:{row['row']}"
                x = tuple(float(row[f"x{i}"]) for i in range(problem.space.dimension))
                metrics = {name: float(row[name]) for name in problem.scales}
                result.append(Candidate(key, x, metrics, self))
        return result

    def _adaptive(self):
        result = {}
        for job in self.study.jobs:
            for path in sorted((self.path / job / "adaptive").glob("[0-9]*.npz")):
                # Only immutable batches are cached; a running study can still publish new files.
                if path not in self._batches:
                    with np.load(path, allow_pickle=False) as data:
                        columns = {k: data[k] for k in data.files if "/" in k}
                        self._batches[path] = {f"{job}:{g}:{r}": _estimate(columns, i)
                                               for i, (g, r) in enumerate(data["source"])}
                result.update(self._batches[path])
        return result

    def switching(self):
        """Yield original candidate IDs and typed measurements in checkpoint order per search."""
        for job in self.study.jobs:
            for path in sorted((self.path / job / "switching").glob("[0-9]*.csv")):
                if path not in self._batches:
                    self._batches[path] = _rows(path)
                for saved in self._batches[path]:
                    row = saved.copy()
                    key = f"{job}:{row.pop('generation')}:{row.pop('row')}"
                    row.pop("candidate")
                    yield key, {"checkpoint": int(path.stem), **row}

    def rechecks(self):
        """All adaptively evaluated designs, including failures and untested passes."""
        return [self.candidate(key) for key in self._adaptive()]

    def finalists(self):
        """Each switching-tested design once, with measurements from all checkpoints."""
        return [self.candidate(key) for key in dict.fromkeys(k for k, _ in self.switching())]

    def candidate(self, key):
        """Resolve method-seed:generation:row (one-based generation, zero-based row)."""
        parts = key.split(":")
        if len(parts) != 3 or parts[0] not in self.study.jobs or not all(s.isdecimal() for s in parts[1:]):
            raise ValueError(f"expected a candidate ID like {next(iter(self.study.jobs))}:1:0; see socd opt pareto")
        job, generation, row = parts[0], int(parts[1]), int(parts[2])
        path = self.path / job / "screen" / f"{generation:06d}.npz"
        if not 0 <= row < self.study.population or not path.is_file():
            raise ValueError(f"unknown candidate: {key}; see socd opt pareto {self.path}")
        with np.load(path, allow_pickle=False) as data:
            coordinates = tuple(data["points"][row].tolist())
            screen = _estimate(data, row)
        return Candidate(f"{job}:{generation}:{row}", coordinates, screen.objectives, self, screen)
