"""Tests for prepare_data/parse.py: stream lookup, JSON frame parsing, splitting."""

import json


from prepare_data.parse import (
    extract_grids,
    get_stream,
    parse_eye,
    parse_game,
    split_streams_by_trial,
    xdf_path,
)

CFG = {
    "xdf": {
        "trial_field": "trial_id",
        "episode_end_fields": ["terminated", "truncated"],
    },
    "eyetracker": {"channels": ["device_time_stamp", "avg_gaze_point_x", "avg_gaze_point_y"]},
    "paths": {"raw": "data/raw"},
}


def _frames(rows):
    """Build an XDF-shaped stream dict from a list of per-frame dicts."""
    stamps = [float(i) for i in range(len(rows))]
    series = [[json.dumps(r)] for r in rows]
    return {"time_stamps": stamps, "time_series": series}


class TestGetStream:
    def test_matches_on_the_info_name(self):
        streams = [{"info": {"name": ["SARGame"]}}, {"info": {"name": ["TobiiEyeTracker"]}}]
        assert get_stream(streams, "TobiiEyeTracker") is streams[1]

    def test_missing_name_returns_none(self):
        assert get_stream([{"info": {"name": ["SARGame"]}}], "nope") is None

    def test_stream_without_a_name_key_does_not_raise(self):
        assert get_stream([{"info": {}}], "SARGame") is None


class TestXdfPath:
    def test_follows_the_bids_like_layout(self):
        path = xdf_path("P001", CFG)
        assert path.name == "sub-P001_ses-S001_task-Default_run-001_sarmissiong.xdf"
        assert path.parent.name == "sarmissiong"
        assert path.parts[-4] == "sub-P001"


class TestParseGame:
    def test_keeps_scalar_columns_and_adds_the_timestamp(self):
        stream = _frames([{"trial_id": "T1", "step_count": 0, "grid": [[1, 2]]}])
        rows = parse_game(stream, "trial_id")
        assert list(rows) == ["T1"]
        assert rows["T1"][0]["step_count"] == 0
        assert rows["T1"][0]["timestamp"] == 0.0

    def test_nested_dict_and_list_values_are_dropped(self):
        # The grid array must not survive into the per-frame game rows.
        rows = parse_game(_frames([{"trial_id": "T1", "grid": [[1]], "health": {}}]), "trial_id")
        assert "grid" not in rows["T1"][0]
        assert "health" not in rows["T1"][0]

    def test_malformed_json_frames_are_skipped(self):
        stream = {"time_stamps": [0.0, 1.0], "time_series": [["not json"], ['{"trial_id": "T1"}']]}
        rows = parse_game(stream, "trial_id")
        assert len(rows["T1"]) == 1

    def test_rows_without_the_trial_field_are_dropped(self):
        rows = parse_game(_frames([{"step_count": 0}]), "trial_id")
        assert rows == {}

    def test_non_dict_json_is_skipped(self):
        stream = {"time_stamps": [0.0], "time_series": [["[1, 2, 3]"]]}
        assert parse_game(stream, "trial_id") == {}

    def test_rows_are_grouped_per_trial(self):
        stream = _frames(
            [{"trial_id": "T1"}, {"trial_id": "T2"}, {"trial_id": "T1"}]
        )
        rows = parse_game(stream, "trial_id")
        assert sorted(rows) == ["T1", "T2"]
        assert [r["timestamp"] for r in rows["T1"]] == [0.0, 2.0]


class TestParseEye:
    def test_uses_the_configured_channel_names(self):
        stream = {"time_stamps": [0.0], "time_series": [[0.1, 0.2, 0.3]]}
        ts, data, cols = parse_eye(stream, CFG["eyetracker"]["channels"])
        assert cols == CFG["eyetracker"]["channels"]
        assert list(ts) == [0.0]
        assert list(data[0]) == [0.1, 0.2, 0.3]

    def test_extra_data_columns_get_generated_names(self):
        stream = {"time_stamps": [0.0], "time_series": [[1, 2, 3, 4]]}
        _, _, cols = parse_eye(stream, ["a", "b"])
        assert cols == ["a", "b", "ch2", "ch3"]

    def test_without_channels_everything_is_named_ch_n(self):
        stream = {"time_stamps": [0.0], "time_series": [[1, 2]]}
        _, _, cols = parse_eye(stream, None)
        assert cols == ["ch0", "ch1"]

    def test_values_are_coerced_to_float(self):
        stream = {"time_stamps": [0.0], "time_series": [["1", "2"]]}
        _, data, _ = parse_eye(stream, None)
        assert data.dtype == float


class TestExtractGrids:
    def test_keeps_only_the_first_grid_per_trial(self):
        stream = _frames(
            [{"trial_id": "T1", "grid": [1]}, {"trial_id": "T1", "grid": [2]}]
        )
        assert extract_grids(stream, "trial_id") == {"T1": [1]}

    def test_can_also_carry_victim_health(self):
        stream = _frames([{"trial_id": "T1", "grid": [1], "victim_health": {"a": 1}}])
        assert extract_grids(stream, "trial_id", include_victim_health=True) == {
            "T1": {"grid": [1], "victim_health": {"a": 1}}
        }

    def test_frames_without_a_grid_are_ignored(self):
        assert extract_grids(_frames([{"trial_id": "T1"}]), "trial_id") == {}


def _run_rows(n, trial="T1", terminated=None, start=0):
    rows = []
    for i in range(n):
        row = {"trial_id": trial, "step_count": start + i}
        if terminated is not None:
            row["terminated"] = terminated[i]
        rows.append(row)
    return rows


class TestSplitStreamsByTrial:
    def _eye_stream(self, stamps):
        return {"time_stamps": stamps, "time_series": [[s, 0.5, 0.5] for s in stamps]}

    def test_single_run_when_nothing_terminates(self):
        game = _frames(_run_rows(4))
        eye = self._eye_stream([0.0, 1.0, 2.0, 3.0])
        result = split_streams_by_trial(game, eye, CFG)
        assert list(result["T1"]) == [1]
        assert len(result["T1"][1]["game"]) == 4

    def test_splits_on_a_terminated_frame_followed_by_more_actions(self):
        game = _frames(_run_rows(4, terminated=[False, True, False, False]))
        eye = self._eye_stream([0.0, 1.0, 2.0, 3.0])
        result = split_streams_by_trial(game, eye, CFG)
        assert sorted(result["T1"]) == [1, 2]
        assert len(result["T1"][1]["game"]) == 2
        assert len(result["T1"][2]["game"]) == 2

    def test_eye_rows_are_sliced_to_the_run_time_range(self):
        game = _frames(_run_rows(4, terminated=[False, True, False, False]))
        eye = self._eye_stream([0.0, 1.0, 2.0, 3.0])
        result = split_streams_by_trial(game, eye, CFG)
        assert list(result["T1"][1]["eye_tracking"]["timestamp"]) == [0.0, 1.0]
        assert list(result["T1"][2]["eye_tracking"]["timestamp"]) == [2.0, 3.0]

    def test_eye_frame_carries_the_timestamp_and_configured_channels(self):
        game = _frames(_run_rows(2))  # game frames sit at t = 0.0 and 1.0
        eye = self._eye_stream([0.0, 1.0])
        result = split_streams_by_trial(game, eye, CFG)
        frame = result["T1"][1]["eye_tracking"]
        assert list(frame.columns) == ["timestamp", *CFG["eyetracker"]["channels"]]
        assert list(frame["timestamp"]) == [0.0, 1.0]
        # The raw x/y channels are kept normalized; _preprocess_eye scales them.
        assert list(frame["avg_gaze_point_x"]) == [0.5, 0.5]

    def test_a_step_count_reset_starts_a_new_run(self):
        game = _frames(
            [
                {"trial_id": "T1", "step_count": 5},
                {"trial_id": "T1", "step_count": 6},
                {"trial_id": "T1", "step_count": 0},
            ]
        )
        eye = self._eye_stream([0.0, 1.0, 2.0])
        result = split_streams_by_trial(game, eye, CFG)
        assert sorted(result["T1"]) == [1, 2]

    def test_rows_are_reordered_by_timestamp_before_splitting(self):
        stream = {
            "time_stamps": [2.0, 0.0, 1.0],
            "time_series": [
                [json.dumps({"trial_id": "T1", "step_count": 2})],
                [json.dumps({"trial_id": "T1", "step_count": 0})],
                [json.dumps({"trial_id": "T1", "step_count": 1})],
            ],
        }
        eye = self._eye_stream([0.0, 1.0, 2.0])
        result = split_streams_by_trial(stream, eye, CFG)
        assert list(result["T1"][1]["game"]["step_count"]) == [0, 1, 2]

    def test_each_trial_is_split_independently(self):
        game = _frames([{"trial_id": "T1", "step_count": 0}, {"trial_id": "T2", "step_count": 0}])
        eye = self._eye_stream([0.0, 1.0])
        result = split_streams_by_trial(game, eye, CFG)
        assert sorted(result) == ["T1", "T2"]

    def test_truncated_also_ends_an_episode(self):
        rows = [{"trial_id": "T1", "step_count": i, "truncated": i == 1} for i in range(3)]
        eye = self._eye_stream([0.0, 1.0, 2.0])
        result = split_streams_by_trial(_frames(rows), eye, CFG)
        assert sorted(result["T1"]) == [1, 2]

    def test_string_true_counts_as_terminated(self):
        rows = [
            {"trial_id": "T1", "step_count": i, "terminated": "true" if i == 1 else "false"}
            for i in range(3)
        ]
        eye = self._eye_stream([0.0, 1.0, 2.0])
        result = split_streams_by_trial(_frames(rows), eye, CFG)
        assert sorted(result["T1"]) == [1, 2]

    def test_timestamps_are_compared_as_numbers_not_strings(self):
        # String timestamps would sort lexicographically and mis-slice the eye data.
        rows = [{"trial_id": "T1", "step_count": i} for i in range(3)]
        stream = {
            "time_stamps": [0.0, 1.0, 2.0],
            "time_series": [[json.dumps(r)] for r in rows],
        }
        eye = self._eye_stream([0.0, 1.0, 2.0])
        result = split_streams_by_trial(stream, eye, CFG)
        assert result["T1"][1]["eye_tracking"]["timestamp"].iloc[-1] == 2.0
