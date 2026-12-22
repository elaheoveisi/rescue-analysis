"""Tests for features/aoi_fixation.py: bounding-box labeling and AOI features."""

import pandas as pd
import pytest

from features.aoi_fixation import (
    DEFAULT_OFFSCREEN_LABEL,
    aoi_fixation_stats,
    aoi_labels,
    aoi_transition_matrix,
    build_aoi_features,
    label_fixations,
    run_aoi,
)

AOIS = [
    {"name": "info_panel", "x_min": 1230, "x_max": 1770, "y_min": 0, "y_max": 540},
    {"name": "chat_panel", "x_min": 1230, "x_max": 1770, "y_min": 540, "y_max": 1080},
]


def _fixations(points, durations=None):
    durations = durations if durations is not None else [100] * len(points)
    return pd.DataFrame(
        {"x": [p[0] for p in points], "y": [p[1] for p in points], "duration_ms": durations}
    )


class TestLabelFixations:
    def test_points_inside_a_panel_get_its_name(self):
        df = label_fixations(_fixations([(1300, 100), (1300, 600)]), AOIS)
        assert list(df["aoi"]) == ["info_panel", "chat_panel"]

    def test_points_outside_every_panel_are_offscreen(self):
        df = label_fixations(_fixations([(100, 500)]), AOIS)
        assert list(df["aoi"]) == [DEFAULT_OFFSCREEN_LABEL]

    def test_min_edges_are_inclusive(self):
        df = label_fixations(_fixations([(1230, 0)]), AOIS)
        assert df["aoi"].iloc[0] == "info_panel"

    def test_max_edges_are_exclusive_so_panels_do_not_double_count(self):
        # x_max and y_max belong to the next region, so a boundary pixel can only
        # land in one AOI.
        labeled = label_fixations(_fixations([(1770, 0)]), AOIS)["aoi"].iloc[0]
        assert labeled == DEFAULT_OFFSCREEN_LABEL
        assert label_fixations(_fixations([(1300, 540)]), AOIS)["aoi"].iloc[0] == "chat_panel"

    def test_empty_input_keeps_the_column(self):
        df = label_fixations(_fixations([]), AOIS)
        assert list(df["aoi"]) == []

    def test_input_frame_is_not_mutated(self):
        original = _fixations([(1300, 100)])
        label_fixations(original, AOIS)
        assert "aoi" not in original.columns


class TestAoiFixationStats:
    def test_empty_returns_two_empty_series(self):
        dur, counts = aoi_fixation_stats(label_fixations(_fixations([]), AOIS))
        assert dur.empty and counts.empty

    def test_dwell_is_summed_and_counts_are_rows_per_aoi(self):
        df = label_fixations(
            _fixations([(1300, 100), (1300, 100), (1300, 600)], durations=[100, 150, 50]), AOIS
        )
        dur, counts = aoi_fixation_stats(df)
        assert dur["info_panel"] == 250
        assert dur["chat_panel"] == 50
        assert counts["info_panel"] == 2
        assert counts["chat_panel"] == 1


class TestAoiTransitionMatrix:
    def test_counts_consecutive_labeled_fixations(self):
        df = label_fixations(
            _fixations([(1300, 100), (1300, 600), (1300, 100)]), AOIS
        )
        matrix = aoi_transition_matrix(df, AOIS)
        assert matrix.loc["info_panel", "chat_panel"] == 1
        assert matrix.loc["chat_panel", "info_panel"] == 1
        assert matrix.to_numpy().sum() == 2

    def test_offscreen_fixations_are_dropped_before_pairing(self):
        # The offscreen gaze between the two panels is filtered out first, so the
        # two panels still pair up directly.
        df = label_fixations(_fixations([(1300, 100), (100, 100), (1300, 600)]), AOIS)
        matrix = aoi_transition_matrix(df, AOIS)
        assert matrix.loc["info_panel", "chat_panel"] == 1

    def test_shape_is_aois_by_aois_without_the_offscreen_label(self):
        matrix = aoi_transition_matrix(label_fixations(_fixations([]), AOIS), AOIS)
        assert list(matrix.index) == ["info_panel", "chat_panel"]
        assert matrix.shape == (2, 2)


class TestAoiLabels:
    def test_appends_the_offscreen_label(self):
        assert aoi_labels(AOIS) == ["info_panel", "chat_panel", "offscreen"]

    def test_honours_a_custom_offscreen_label(self):
        assert aoi_labels(AOIS, "none") == ["info_panel", "chat_panel", "none"]

    def test_no_aois_still_reports_offscreen(self):
        assert aoi_labels([]) == ["offscreen"]


class TestBuildAoiFeatures:
    @pytest.fixture()
    def labeled(self):
        return label_fixations(
            _fixations(
                [(1300, 100), (1300, 100), (1300, 600), (100, 100)],
                durations=[100, 100, 200, 600],
            ),
            AOIS,
        )

    def test_dwell_percentages_are_over_total_dwell(self, labeled):
        feats = build_aoi_features(labeled, pd.DataFrame(), AOIS)
        total = 1000  # 100 + 100 + 200 + 600, offscreen dwell included
        assert feats["info_panel_pct_dur"] == pytest.approx(200 / total)
        assert feats["chat_panel_pct_dur"] == pytest.approx(200 / total)
        assert feats["offscreen_pct_dur"] == pytest.approx(600 / total)

    def test_zero_total_dwell_gives_none_rather_than_division_by_zero(self):
        feats = build_aoi_features(_fixations([]), pd.DataFrame(), AOIS)
        assert feats["info_panel_pct_dur"] is None

    def test_fixation_counts_cover_every_label_including_offscreen(self, labeled):
        feats = build_aoi_features(labeled, pd.DataFrame(), AOIS)
        assert feats["n_fixations_info_panel"] == 2
        assert feats["n_fixations_chat_panel"] == 1
        assert feats["n_fixations_offscreen"] == 1

    def test_absent_aoi_counts_as_zero_fixations(self):
        # build_aoi_features expects already-labeled fixations, as run_aoi returns.
        labeled = label_fixations(_fixations([(100, 100)]), AOIS)
        feats = build_aoi_features(labeled, pd.DataFrame(), AOIS)
        assert feats["n_fixations_info_panel"] == 0

    def test_transition_columns_are_named_from_src_to_dst(self, labeled):
        trans = aoi_transition_matrix(labeled, AOIS)
        feats = build_aoi_features(labeled, trans, AOIS)
        # Label order is info, info, chat (offscreen dropped before pairing).
        assert feats["transitions_info_panel_info_panel"] == 1
        assert feats["transitions_info_panel_chat_panel"] == 1
        assert feats["transitions_chat_panel_chat_panel"] == 0

    def test_empty_transition_matrix_omits_transition_keys(self, labeled):
        feats = build_aoi_features(labeled, pd.DataFrame(), AOIS)
        assert not [k for k in feats if k.startswith("transitions_")]


class TestRunAoi:
    def test_returns_both_tables(self):
        result = run_aoi(_fixations([(1300, 100), (1300, 600)]), AOIS)
        assert set(result) == {"fix_aoi", "transitions"}
        assert list(result["fix_aoi"]["aoi"]) == ["info_panel", "chat_panel"]
        assert result["transitions"].shape == (2, 2)
