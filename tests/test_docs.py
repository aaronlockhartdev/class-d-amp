"""Run the Python examples in page order, without using a developer's saved runs."""
import io
import os
import re
import runpy
import unittest
from contextlib import chdir, redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


class DocumentationTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("pymoo") and find_spec("matplotlib"), "requires opt and plot extras")
    def test_python_examples(self):
        from matplotlib import pyplot as plt

        self.addCleanup(plt.close, "all")
        with TemporaryDirectory() as tmp, chdir(tmp), redirect_stdout(io.StringIO()):
            study = runpy.run_path(str(ROOT / "examples/optimization/lead.py"))["study"]
            study.run("runs/lead")
            for path in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]:
                if path.name == "backends.md" and os.getenv("SOCD_TEST_CUDA") != "1":
                    continue  # This page benchmarks CPU against a real GPU.
                namespace = {}
                source = path.read_text()
                for match in re.finditer(r"^```python\n(.*?)^```$", source, re.MULTILINE | re.DOTALL):
                    line = source.count("\n", 0, match.start(1))
                    with self.subTest(page=path.name, line=line + 1):
                        code = compile("\n" * line + match[1], str(path), "exec")
                        exec(code, namespace)  # noqa: S102 - trusted examples from this checkout
