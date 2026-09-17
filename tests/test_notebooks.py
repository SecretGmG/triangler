"""Execute app defaults without launching long, explicitly gated studies."""

import runpy
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "path", sorted(Path("notebooks").glob("*.py")), ids=lambda p: p.stem
)
def test_notebook_defaults(path):
    notebook = runpy.run_path(str(path))
    notebook["app"].run()
