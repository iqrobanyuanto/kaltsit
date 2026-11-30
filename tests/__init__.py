"""Test package bootstrap.

Puts ``src/`` on ``sys.path`` so tests can import ``kaltsit`` without an editable
install. Works under both ``python -m unittest`` and ``pytest``.
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
