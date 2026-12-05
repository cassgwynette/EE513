"""Load the real functions from ``Project01.ipynb`` for testing.

The notebook defines its measurement functions inline, next to plotting and
file-reading cells.  Executing the whole notebook would require the original
Windows paths and raw DNG files, so this helper walks the notebook's AST and
executes only the top-level ``def`` statements.  Imports and constants the
functions expect are supplied in a namespace here.

This keeps the tests pointed at the notebook's actual implementation instead
of a copy that could drift away from it.
"""

from __future__ import annotations

import ast
import json
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # tests must not open figures
import matplotlib.pyplot as plt
import numpy as np

# Keep figure-producing functions from blocking or flashing windows.
plt.show = lambda *args, **kwargs: None

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPO_ROOT / "Project01.ipynb"

# The notebook expects these packages.  Import them here so the extracted
# functions can resolve their globals.
import colour  # noqa: E402
import cv2  # noqa: E402
import exifread  # noqa: E402
import pandas as pd  # noqa: E402
import rawpy  # noqa: E402
from matplotlib import patches  # noqa: E402

# ``psu_imaging`` lives one directory above this repo in the local course
# layout.  Only a couple of convenience functions use it; the core
# measurement functions below are independent of it.
for candidate in (REPO_ROOT, REPO_ROOT.parent):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

try:
    import psu_imaging as psu
except ImportError:  # pragma: no cover - only needed by capture_edge/flat_pair
    psu = None


def _top_level_functions():
    """Yield every top-level function definition in notebook order."""
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        try:
            tree = ast.parse(source)
        except SyntaxError:
            # Ignore malformed/empty cells; the measurement cells parse fine.
            continue
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                yield node


def _base_namespace():
    return {
        "__name__": "project01_notebook",
        "__file__": str(NOTEBOOK_PATH),
        "np": np,
        "plt": plt,
        "patches": patches,
        "cv2": cv2,
        "rawpy": rawpy,
        "exifread": exifread,
        "pd": pd,
        "colour": colour,
        "Path": Path,
        "Fraction": Fraction,
        "defaultdict": defaultdict,
        "psu": psu,
        # Notebook globals used by the extracted functions.
        "BOARD": (9, 6),
        "SQUARE_MM": 20.0,
        "SIGMA": 1.0,
        "PRNU": 0.012,
        "actual_saturation": 1023,
    }


def load_notebook_functions() -> dict:
    """Return a namespace containing all functions defined in the notebook."""
    namespace = _base_namespace()
    for node in _top_level_functions():
        module = ast.Module(body=[node], type_ignores=[])
        code = compile(
            module,
            filename=f"{NOTEBOOK_PATH.name}:{node.name}",
            mode="exec",
        )
        exec(code, namespace)
    return namespace


NB = load_notebook_functions()
