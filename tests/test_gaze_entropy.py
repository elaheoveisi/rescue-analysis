"""Tests for features/gaze_entropy.py: SGE, DTE, GTE and the transition matrix."""

from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from features.gaze_entropy import (
    build_transition_matrix,
    dte,
    gte,
    regroup_obj_type,
    sge,
)


def _labeled(obj_types, durations=None):
    durations = durations if durations is not None else [100] * len(obj_types)
    return pd.DataFrame({"obj_type": obj_types, "duration_ms": durations})


class TestSge:
    def test_uniform_labels_give_log2_of_category_count(self):
        # Four equally frequent categories: H = -4 * (0.25 * log2 0.25) = 2 bits.
        assert sge(_labeled(["a", "b", "c", "d"])) == pytest.approx(2.0)

    def test_single_category_is_zero_entropy(self):
        # The 1e-12 smoothing inside log2 leaves a ~1e-12 residue, not exactly 0.
        assert sge(_labeled(["a", "a", "a"])) == pytest.approx(0.0, abs=1e-9)

    def test_offscreen_rows_are_excluded(self):
        # With offscreen dropped this is the same two-category uniform case.
        frame = _labeled(["a", "b", "offscreen", "offscreen"])
        assert sge(frame) == pytest.approx(1.0)

    def test_all_offscreen_returns_none(self):
        assert sge(_labeled(["offscreen", "offscreen"])) is None

    def test_empty_frame_returns_none(self):
        assert sge(_labeled([])) is None


class TestDte:
    def test_weights_by_duration_not_count(self):
        # Equal counts, but 900ms on "a" vs 100ms on "b" is far from uniform.
        frame = _labeled(["a", "b"], durations=[900, 100])
        value = dte(frame)
        expected = -(0.9 * np.log2(0.9) + 0.1 * np.log2(0.1))
        assert value == pytest.approx(expected)
        assert value < sge(frame)

    def test_uniform_durations_match_sge(self):
        # Equal total duration per category: duration weighting == count weighting.
        frame = _labeled(["a", "b", "c", "d"], durations=[25, 25, 25, 25])
        assert dte(frame) == pytest.approx(sge(_labeled(["a", "b", "c", "d"])))

    def test_offscreen_rows_are_excluded(self):
        frame = _labeled(["a", "b", "offscreen"], durations=[100, 100, 5000])
        assert dte(frame) == pytest.approx(1.0)

    def test_zero_total_duration_returns_none(self):
        assert dte(_labeled(["a", "b"], durations=[0, 0])) is None

    def test_all_offscreen_returns_none(self):
        assert dte(_labeled(["offscreen"], durations=[100])) is None


class TestGte:
    def test_deterministic_chain_has_zero_entropy(self):
        matrix = build_transition_matrix(_labeled(["a", "b", "c", "d"]), ["a", "b", "c"])
        assert gte(matrix) == pytest.approx(0.0, abs=1e-9)

    def test_no_transitions_returns_none(self):
        matrix = build_transition_matrix(_labeled(["a"]), ["a", "b"])
        assert gte(matrix) is None

    def test_even_branch_from_one_state_is_one_bit(self):
        # a -> b and a -> c, one each: p(b|a) = p(c|a) = 0.5, H = 1 bit.
        matrix = pd.DataFrame(
            [[0, 1, 1], [0, 0, 0], [0, 0, 0]], index=["a", "b", "c"], columns=["a", "b", "c"]
        )
        assert gte(matrix) == pytest.approx(1.0)

    def test_weighted_by_time_in_source_state(self):
        # a is visited far more often than b, so a's (high-entropy) transitions
        # dominate the average.
        high = pd.DataFrame(
            [[0, 1, 1, 1, 1], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]],
            index=["a", "b", "c", "d", "e"],
            columns=["a", "b", "c", "d", "e"],
        )
        low = pd.DataFrame(
            [[0, 1, 1, 1, 1], [0, 1, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]],
            index=["a", "b", "c", "d", "e"],
            columns=["a", "b", "c", "d", "e"],
        )
        assert gte(high) == pytest.approx(2.0)
        assert gte(low) < gte(high)


class TestBuildTransitionMatrix:
    def test_counts_consecutive_pairs_only(self):
        matrix = build_transition_matrix(_labeled(["a", "b", "a"]), ["a", "b"])
        assert matrix.loc["a", "b"] == 1
        assert matrix.loc["b", "a"] == 1
        assert matrix.loc["a", "a"] == 0
        assert matrix.to_numpy().sum() == 2

    def test_untracked_types_are_dropped_before_pairing(self):
        # seq is filtered to `types` first, then paired -- so "x" disappearing
        # joins a->b into one transition rather than breaking the pair.
        matrix = build_transition_matrix(_labeled(["a", "x", "b"]), ["a", "b"])
        assert matrix.loc["a", "b"] == 1
        assert list(matrix.index) == ["a", "b"]

    def test_shape_follows_the_given_types(self):
        matrix = build_transition_matrix(_labeled([]), ["a", "b", "c"])
        assert matrix.shape == (3, 3)
        assert matrix.to_numpy().sum() == 0


class TestRegroupObjType:
    groups: ClassVar[dict[str, list[str]]] = {
        "Victim": ["victim", "fake_victim"],
        "Interface": ["info_panel"],
    }

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("victim", "Victim"),
            ("fake_victim", "Victim"),
            ("info_panel", "Interface"),
        ],
    )
    def test_configured_members_map_to_their_group(self, raw, expected):
        assert regroup_obj_type(raw, self.groups) == expected

    @pytest.mark.parametrize("raw", ["wall", "offscreen", "empty"])
    def test_unlisted_types_pass_through_unchanged(self, raw):
        assert regroup_obj_type(raw, self.groups) == raw

    def test_empty_groups_pass_everything_through(self):
        assert regroup_obj_type("victim", {}) == "victim"
