"""Pytest setup for the analysis package.

The pipeline modules import each other as top-level packages (``from
features.game_steps import ...``, ``from classification.classifier import ...``),
which means ``analysis/`` itself -- not the repo root -- is the import root, the
same way ``python analysis/main.py`` resolves them. Add it to sys.path so the
tests can import the modules the same way the pipeline does.
"""

import sys
from pathlib import Path

ANALYSIS_DIR = Path(__file__).resolve().parents[1] / "analysis"

if str(ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_DIR))
