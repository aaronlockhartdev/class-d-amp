"""Read saved data without importing a study script, CUDA, or a search algorithm."""
import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .study import SCORING, Study


def _rows(path):
    if not path.exists():
        return []
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


@dataclass(frozen=True)
class Candidate:
    """One saved estimate, with separate switching measurements by plant if tested."""
    id: str
    coordinates: tuple[float, ...]
    metrics: dict[str, float]
    switching: tuple[dict, ...]
    _problem: object = field(repr=False)

    @property
    def parameters(self):
        values = self._problem.space.values([self.coordinates])
        return {key: float(value[0]) for key, value in values.items()}

    def amplifier(self, plant=0):
        return self._problem.space.amplifier(self.coordinates, self._problem.plants[plant])

    def loop(self, plant=0):
        return self.amplifier(plant).loop


@dataclass(frozen=True)
class Run:
    path: Path
    study: Study = field(repr=False)

    @classmethod
    def open(cls, directory):
        path = Path(directory)
        return cls(path, Study._load(path / "study.json"))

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

    def resume(self, *, workers=None, resources=None, progress=None):
        """Replay already saved generations and run only unfinished work."""
        import fcntl

        workers = self.study._workers(workers, resources)
        with (self.path / "study.json").open() as file:
            if json.load(file).get("scoring") != SCORING:
                raise ValueError("older scoring policy: start a new run instead of resuming")
            try:
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"{self.path} already has a writer") from exc
            self.study._execute(self, workers, progress)
        return self

    def pareto(self):
        """Latest screen front per job. IDs address the original generation and row."""
        result = []
        problem = self.study.problem
        for job in self.study.jobs:
            folder = self.path / job
            front = _rows(folder / "pareto.csv")
            pending = {tuple(float(row[f"x{i}"]) for i in range(problem.space.dimension)): row for row in front}
            for path in sorted(folder.glob("[0-9]*.npz")):
                if not pending:
                    break
                with np.load(path, allow_pickle=False) as data:
                    for i, x in enumerate(data["points"].tolist()):
                        row = pending.pop(tuple(x), None)
                        if row is not None:
                            key = f"{job}:{int(path.stem)+1}:{i}"
                            metrics = {name: float(row[name]) for name in problem.scales}
                            result.append(Candidate(key, tuple(x), metrics, (), problem))
            if pending:
                raise ValueError(f"{folder}: front does not match saved checkpoints")
        return result

    def finalists(self):
        """Adaptive estimates for switching-tested designs, including unsuccessful tests."""
        result = []
        for job in self.study.jobs:
            folder = self.path / job
            for path in sorted(folder.glob("switching-*.csv")):
                _, generation, count, _ = path.stem.split("-")
                records = {}
                for row in _rows(path):
                    records.setdefault(int(row["candidate"]), []).append(row)
                for i, rows in records.items():
                    result.append(self._candidate(job, f"adaptive-{generation}-{count}", i, tuple(rows)))
        return result

    def _candidate(self, job, batch, i, switching=()):
        adaptive = batch.startswith("adaptive-")
        stem = batch if adaptive else f"{int(batch)-1:06d}"
        with np.load(self.path / job / f"{stem}.npz", allow_pickle=False) as data:
            if not 0 <= i < len(data["points"]):
                raise ValueError("row outside population")
            coordinates = tuple(data["points"][i].tolist())
            metrics = {k.split("/")[1]: data[k][i].item() for k in data.files if k.startswith("objectives/")}
        return Candidate(f"{job}:{batch}:{i}", coordinates, metrics, switching, self.study.problem)

    def candidate(self, key):
        """Resolve a displayed ID or job:generation:row (one-based generation, zero-based row)."""
        job, batch, row = key.split(":")
        if job in self.study.jobs and row.isdecimal():
            if batch.isdecimal() and int(batch) > 0:
                return self._candidate(job, batch, int(row))
            for member in self.finalists():
                if member.id == key:
                    return member
        raise ValueError(f"unknown candidate: {key}")
