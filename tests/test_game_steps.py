"""Tests for features/game_steps.py: action clocks, event timelines, window slicing."""

import numpy as np
import pandas as pd
import pytest

from features.game_steps import (
    action_timestamps,
    event_timeline,
    games_event_timeline,
    window_slice,
)


def _game(steps, timestamps=None, alt=None, **extra):
    # astype(float) keeps None as NaN instead of raising on float(None).
    timestamps = (
        timestamps if timestamps is not None else pd.Series(steps).astype(float).tolist()
    )
    alt = alt if alt is not None else [False] * len(steps)
    return pd.DataFrame(
        {
            "total_steps": steps,
            "timestamp": timestamps,
            "alt_pressed": alt,
            **extra,
        }
    )


class TestActionTimestamps:
    def test_maps_each_action_to_its_earliest_timestamp(self):
        game = _game([0, 0, 1, 2], timestamps=[10.0, 11.0, 12.0, 13.0])
        result = action_timestamps(game)
        assert result[0] == 10.0  # the duplicate action keeps its first frame
        assert result[1] == 12.0
        assert list(result.index) == [0, 1, 2]

    def test_accepts_numeric_strings(self):
        game = pd.DataFrame({"total_steps": ["0", "1"], "timestamp": ["1.5", "2.5"]})
        assert list(action_timestamps(game).values) == [1.5, 2.5]

    def test_single_action_does_not_trip_the_monotonicity_check(self):
        assert len(action_timestamps(_game([0]))) == 1

    def test_missing_column_raises(self):
        with pytest.raises(KeyError):
            action_timestamps(pd.DataFrame({"total_steps": [0, 1]}))

    def test_non_numeric_value_raises(self):
        with pytest.raises(ValueError, match='Unable to parse string "a"'):
            action_timestamps(_game([0, 1]).assign(total_steps=["a", "b"]))

    @pytest.mark.parametrize(
        "steps,message",
        [
            ([0, 1, None], "Missing or invalid action counter/timestamp"),
            ([0, float("nan")], "Missing or invalid action counter/timestamp"),
            ([0, float("inf")], "Missing or invalid action counter/timestamp"),
            ([-1, 0], "nondecreasing integer"),
            ([0, 0.5], "nondecreasing integer"),
            ([0, 1, 0], "nondecreasing integer"),
        ],
    )
    def test_rejects_bad_action_counters(self, steps, message):
        with pytest.raises(ValueError, match=message):
            action_timestamps(_game(steps))

    def test_decreasing_step_count_flags_a_stale_split(self):
        game = _game([0, 1, 2], step_count=[5, 4, 6])
        with pytest.raises(ValueError, match="Old run boundaries"):
            action_timestamps(game)

    def test_absent_step_count_column_is_fine(self):
        assert len(action_timestamps(_game([0, 1]))) == 2

    def test_all_null_step_count_is_fine(self):
        game = _game([0, 1], step_count=[None, None])
        assert len(action_timestamps(game)) == 2


class TestEventTimeline:
    @pytest.mark.parametrize(
        "interval", [0, -1, 2.5, "50", None], ids=["zero", "negative", "float", "str", "none"]
    )
    def test_interval_must_be_a_positive_integer(self, interval):
        with pytest.raises(ValueError, match="positive integer"):
            event_timeline(_game([0, 1, 2]), interval)

    def test_reconstructs_the_auto_countdown(self):
        # Alt never pressed: automatic help lands on steps 2 and 4 at interval 2.
        result = event_timeline(_game([0, 1, 2, 3, 4]), 2)
        assert list(result["step"]) == [2, 4]
        assert list(result["label"]) == [0, 0]
        assert set(result["event_basis"]) == {"reconstructed_countdown"}

    def test_an_alt_press_resets_the_countdown(self):
        # The press at step 3 restarts the timer, so step 4 is no longer due.
        result = event_timeline(_game([0, 1, 2, 3, 4], alt=[False, False, False, True, False]), 2)
        assert list(result["step"]) == [2, 3]
        assert list(result["label"]) == [0, 1]
        assert list(result["event_basis"]) == ["reconstructed_countdown", "recorded_alt"]

    def test_only_the_first_press_of_a_held_key_counts(self):
        result = event_timeline(_game([0, 1, 2], alt=[False, True, True]), 10)
        assert list(result["step"]) == [1]
        assert list(result["label"]) == [1]

    def test_no_events_yields_an_empty_frame_with_the_right_columns(self):
        result = event_timeline(_game([0, 1], timestamps=[0.0, 1.0]), 100)
        assert result.empty
        assert list(result.columns) == ["step", "timestamp", "label", "event_basis"]

    def test_empty_game_returns_an_empty_frame(self):
        frame = pd.DataFrame(columns=["total_steps", "timestamp", "alt_pressed"])
        assert event_timeline(frame, 5).empty

    def test_empty_object_dtype_frame_does_not_raise(self):
        # Regression: np.isfinite rejects the object dtype of a bare empty frame,
        # which used to blow up before event_timeline's own frame.empty branch.
        frame = pd.DataFrame(columns=["total_steps", "timestamp", "alt_pressed"])
        assert frame.dtypes.eq(object).all()
        result = action_timestamps(frame)
        assert result.empty
        assert result.name == "timestamp"

    def test_recorded_request_source_is_used_verbatim(self):
        game = _game(
            [0, 1, 2, 3],
            llm_request_source=["none", "manual", "none", "auto"],
            llm_request_id=[None, "r1", None, "a1"],
        )
        result = event_timeline(game, 2)
        assert list(result["step"]) == [1, 3]
        assert list(result["label"]) == [1, 0]
        assert set(result["event_basis"]) == {"recorded_request"}

    def test_recorded_requests_without_an_id_deduplicate_by_source_change(self):
        game = _game(
            [0, 1, 2, 3], llm_request_source=["none", "manual", "manual", "auto"]
        )
        result = event_timeline(game, 2)
        # The repeated "manual" frame on the next action is not a second request.
        assert list(result["step"]) == [1, 3]

    def test_recorded_rows_with_a_null_id_are_dropped(self):
        game = _game(
            [0, 1, 2],
            llm_request_source=["none", "manual", "auto"],
            llm_request_id=[None, None, "a"],
        )
        result = event_timeline(game, 2)
        assert list(result["step"]) == [2]


class TestGamesEventTimeline:
    def test_joins_runs_of_one_trial_in_time_order(self):
        # Given out of order, the runs must still be concatenated by timestamp so
        # the countdown continues across the run boundary instead of restarting.
        run1 = _game([0, 1], timestamps=[0.0, 1.0])
        run2 = _game([2, 3], timestamps=[2.0, 3.0])
        timeline = games_event_timeline([run2, run1], 2)
        assert timeline["step"].tolist() == [2]

    def test_duplicate_timestamps_across_runs_are_collapsed(self):
        # Overlapping run frames must not count the same action twice.
        run = _game([0, 1, 2], timestamps=[0.0, 1.0, 2.0])
        duplicated = games_event_timeline([run, run], 1)
        single = games_event_timeline([run], 1)
        assert single["step"].tolist() == [1, 2]
        assert duplicated["step"].tolist() == single["step"].tolist()

    def test_drops_all_null_columns_before_concatenating(self):
        # A reset-only episode can carry optional columns the active one lacks;
        # pd.concat would fail on the mismatch without the dropna(axis=1) first.
        run1 = _game([0, 1], timestamps=[0.0, 1.0], extra_col=[None, None])
        run2 = _game([2], timestamps=[2.0], other=[7])
        assert games_event_timeline([run1, run2], 1000).empty


class TestWindowSlice:
    @pytest.fixture()
    def events(self):
        return pd.DataFrame(
            {
                "start_ms": [0, 500, 900, 1200],
                "end_ms": [100, 600, 1000, 1300],
                "duration_ms": [100, 100, 100, 100],
            }
        )

    def test_window_is_half_open_at_the_upper_end(self, events):
        # The event at exactly 1000 excludes the onset at 1000 but keeps 900.
        result = window_slice(events, "start_ms", 500, 1000)
        assert list(result["start_ms"]) == [500, 900]

    def test_lower_bound_is_inclusive(self, events):
        assert list(window_slice(events, "start_ms", 0, 100)["start_ms"]) == [0]

    def test_excludes_events_that_finish_after_the_window(self, events):
        # start 900 / end 1000 still terminates inside the window and is kept.
        assert list(window_slice(events, "start_ms", 900, 1000)["start_ms"]) == [900]
        assert window_slice(events, "start_ms", 900, 999).empty

    def test_falls_back_to_duration_when_there_is_no_end_column(self):
        frame = pd.DataFrame({"start_ms": [0, 900], "duration_ms": [100, 200]})
        # 900 + 200 = 1100 > 1000, so only the first event is complete.
        assert list(window_slice(frame, "start_ms", 0, 1000)["start_ms"]) == [0]

    def test_non_start_time_column_is_not_duration_filtered(self):
        frame = pd.DataFrame({"rel_ms": [0, 900], "duration_ms": [100, 200]})
        assert list(window_slice(frame, "rel_ms", 0, 1000)["rel_ms"]) == [0, 900]

    def test_empty_input_returns_empty(self, events):
        assert window_slice(events, "start_ms", 5000, 6000).empty

    def test_preserves_other_columns(self, events):
        assert "duration_ms" in window_slice(events, "start_ms", 0, 100).columns


class TestNoFutureGazeLeakage:
    """The windowing invariant: an event's features may never see later gaze."""

    def test_a_fixation_starting_at_the_event_is_excluded(self):
        frame = pd.DataFrame({"start_ms": [999.0, 1000.0], "end_ms": [999.5, 1000.5]})
        assert list(window_slice(frame, "start_ms", 0, 1000.0)["start_ms"]) == [999.0]

    def test_a_fixation_spanning_the_event_is_excluded(self):
        # Half-open onsets are not enough: a fixation still open at the event
        # would expose gaze collected after it, so end_ms is filtered too.
        frame = pd.DataFrame({"start_ms": [950.0], "end_ms": [1050.0]})
        assert window_slice(frame, "start_ms", 0, 1000.0).empty

    def test_a_fixation_fully_inside_the_window_is_kept(self):
        frame = pd.DataFrame({"start_ms": [950.0], "end_ms": [999.0]})
        assert list(window_slice(frame, "start_ms", 0, 1000.0)["start_ms"]) == [950.0]

    def test_nan_is_used_rather_than_a_zero_for_no_events(self):
        from features.gaze_window_stats import scanpath_length_rate

        empty = pd.DataFrame({"x": [], "y": []})
        assert np.isnan(scanpath_length_rate(empty, 2))
