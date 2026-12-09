"""Make the `analysis/` package folder importable in tests (as main.py runs from it)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
