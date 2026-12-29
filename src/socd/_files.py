"""Publish complete artifacts only. Resuming a run never adopts an unrelated folder."""
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


@contextmanager
def output(path, *, force=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not force:
        raise FileExistsError(f"{path} exists; choose another path or use --force")
    with NamedTemporaryFile(dir=path.parent, suffix=path.suffix, prefix=".tmp-", delete=False) as file:
        temp = Path(file.name)
    try:
        yield temp
        if force:
            temp.replace(path)
        else:
            os.link(temp, path)  # Don't overwrite a file created while we were computing.
    finally:
        temp.unlink(missing_ok=True)


def save_json(path, data, *, replace=True):
    with output(path, force=replace) as temp:
        temp.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")


def run_directory(directory, kind, settings, *, resume=False):
    root = Path(directory)
    plan = {"version": 3, "kind": kind, "settings": settings}
    manifest = root / "manifest.json"
    if resume and root.exists():
        if not manifest.is_file() or json.loads(manifest.read_text()) != json.loads(json.dumps(plan)):
            raise ValueError(f"{root}: incompatible checkpoint for {kind}; use a new directory")
    else:
        root.mkdir(parents=True)
        save_json(manifest, plan, replace=False)
    return root
