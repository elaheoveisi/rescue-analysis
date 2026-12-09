"""Tests for AOI-free (screen-grid) gaze entropy: sge_general / gte_general."""

import numpy as np
import pandas as pd
import pytest
from features.gaze_entropy import (
    general_entropy_features,
    grid_cell_labels,
    gte_general,
    sge_general,
)

W, H = 1920, 1080


def fixations(points):
    """Fixations 300 ms apart at the given (x, y) pixel positions."""
    return pd.DataFrame(
        {
            "start_ms": np.arange(len(points)) * 300.0,
            "duration_ms": 200.0,
            "x": [p[0] for p in points],
            "y": [p[1] for p in points],
        }
    )


FOUR_CORNERS_ROW0 = [(100, 100), (600, 100), (1100, 100), (1700, 100)]


def test_single_cell_has_zero_entropy():
    fix = fixations([(100, 100)] * 6)
    assert sge_general(fix, W, H) == 0.0
    assert gte_general(fix, W, H) == 0.0


def test_four_cells_equally_used_gives_two_bits():
    fix = fixations(FOUR_CORNERS_ROW0 * 3)
    assert sge_general(fix, W, H) == pytest.approx(2.0)


def test_fixed_cycle_is_fully_predictable():
    fix = fixations(FOUR_CORNERS_ROW0 * 3)
    assert gte_general(fix, W, H) == pytest.approx(0.0, abs=1e-9)


def test_transitions_follow_time_not_row_order():
    ordered = fixations(FOUR_CORNERS_ROW0 * 3)
    shuffled = ordered.sample(frac=1, random_state=0)
    assert gte_general(shuffled, W, H) == pytest.approx(gte_general(ordered, W, H))


def test_normalized_divides_by_log2_cells():
    fix = fixations(FOUR_CORNERS_ROW0 * 3)
    assert sge_general(fix, W, H, grid=(4, 4), normalized=True) == pytest.approx(0.5)


@pytest.mark.parametrize(
    "point, label",
    [((0, 0), "r0_c0"), ((1919, 1079), "r3_c3"), ((960, 540), "r2_c2"),
     ((-1, 100), "offscreen"), ((100, 1080), "offscreen"), ((np.nan, 5), "offscreen")],
)
def test_grid_cell_labels(point, label):
    assert grid_cell_labels(fixations([point]), W, H, (4, 4)).iloc[0] == label


def test_too_few_onscreen_fixations_gives_nan():
    fix = fixations([(-5, 100), (100, 2000), (100, 100)])
    assert np.isnan(sge_general(fix, W, H, min_fixations=2))
    assert np.isnan(gte_general(fix, W, H, min_fixations=2))


def test_empty_window_gives_nan():
    assert np.isnan(sge_general(fixations([]), W, H))


def test_invalid_grid_raises():
    with pytest.raises(ValueError):
        sge_general(fixations([(1, 1)] * 3), W, H, grid=(0, 4))


def test_config_wrapper_reads_settings():
    fix = fixations(FOUR_CORNERS_ROW0 * 3)
    out = general_entropy_features(
        fix, {"grid": [4, 4], "min_fixations": 2, "normalized": True},
        {"screen_w": W, "screen_h": H},
    )
    assert out["sge_general"] == pytest.approx(0.5)
    assert out["gte_general"] == pytest.approx(0.0, abs=1e-9)
