"""Shared pytest setup for the notebook-derived tests."""

from __future__ import annotations

import sys
from pathlib import Path

# Make ``notebook_functions`` importable whether pytest is invoked from the
# repository root or from this directory.
TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))
