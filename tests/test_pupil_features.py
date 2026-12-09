"""Tests for window pupil-diameter features."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))

from features.eye_tracking_features import (  # noqa: E402
    mean_pupil_diameter,
    valid_pupil_samples,
)
from features.game_steps import window_slice  # noqa: E402

EYE_CFG = {"pupil_col": "avg_pupil_diam", "missing": 0.0}


def test_missing_samples_are_excluded_from_mean():
    eye = pd.DataFrame({"avg_pupil_diam": [3.0, 0.0, 5.0]})
    assert mean_pupil_diameter(valid_pupil_samples(eye, EYE_CFG)) == pytest.approx(4.0)


def test_no_valid_sample_gives_none():
    eye = pd.DataFrame({"avg_pupil_diam": [0.0, 0.0]})
    assert mean_pupil_diameter(valid_pupil_samples(eye, EYE_CFG)) is None


def test_missing_pupil_column_gives_none():
    eye = pd.DataFrame({"other": [1.0]})
    assert mean_pupil_diameter(valid_pupil_samples(eye, EYE_CFG)) is None


def test_mean_uses_only_samples_inside_window():
    # Window [1000, 3000): the sample at 3000 ms (the event) must be excluded.
    eye = pd.DataFrame(
        {
            "rel_ms": [500.0, 1000.0, 2000.0, 3000.0],
            "avg_pupil_diam": [9.0, 2.0, 4.0, 9.0],
        }
    )
    window = window_slice(eye, "rel_ms", 1000.0, 3000.0)
    assert mean_pupil_diameter(valid_pupil_samples(window, EYE_CFG)) == pytest.approx(
        3.0
    )
