"""Run the published examples. Blocks on one page share a namespace, in order."""

import contextlib
import io
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).parents[1]


class DocumentationTests(unittest.TestCase):
    def test_examples_run(self):
        pages = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]
        found = 0
        for page in pages:
            blocks = re.findall(r"```python\n(.*?)```", page.read_text(), re.DOTALL)
            found += len(blocks)
            if blocks:
                with (
                    self.subTest(page=str(page.relative_to(ROOT))),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    exec(compile("\n".join(blocks), str(page), "exec"), {"__name__": "example"})  # noqa: S102
        self.assertGreater(found, 10)
