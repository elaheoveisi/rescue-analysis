"""Tests for features/gaze_window_stats.py: the shared per-window statistics."""

from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from features.gaze_window_stats import (
    blink_rate,
    event_rate,
    fixation_dwell_fraction,
    gaze_dispersion,
    last_saccade_features,
    pupil_trend,
    saccade_amplitude_sd,
    saccade_peak_velocity,
    saccade_velocity,
    scanpath_length_rate,
)

EYE_CFG = {"x_col": "gx", "y_col": "gy", "screen_w": 1920, "screen_h": 1080}


def _saccades(rows):
    cols = ["start_ms", "end_ms", "duration_ms", "amplitude"]
    return pd.DataFrame(rows, columns=cols)


class TestEventRate:
    def test_counts_per_second(self):
        assert event_rate(10, 2) == 5.0

    def test_zero_events_is_zero(self):
        assert event_rate(0, 5) == 0.0


class TestFixationDwellFraction:
    def test_fraction_of_the_window(self):
        assert fixation_dwell_fraction(1000, 3, 2) == pytest.approx(0.5)

    def test_no_fixations_is_nan_not_zero(self):
        assert np.isnan(fixation_dwell_fraction(1000, 0, 2))

    def test_none_total_with_fixations_counts_as_zero_dwell(self):
        assert fixation_dwell_fraction(None, 3, 2) == 0.0

    def test_dwell_longer_than_the_window_exceeds_one(self):
        # Callers pass a completed-event duration; nothing clips it here.
        assert fixation_dwell_fraction(5000, 3, 2) == pytest.approx(2.5)


class TestScanpathLengthRate:
    def test_sums_consecutive_fixation_distances_per_second(self):
        wf = pd.DataFrame({"x": [0, 3, 3], "y": [0, 4, 4]})
        assert scanpath_length_rate(wf, 5) == pytest.approx(5.0 / 5)

    def test_fewer_than_two_fixations_is_nan(self):
        assert np.isnan(scanpath_length_rate(pd.DataFrame({"x": [1], "y": [2]}), 2))

    def test_stationary_gaze_is_zero(self):
        wf = pd.DataFrame({"x": [5, 5, 5], "y": [7, 7, 7]})
        assert scanpath_length_rate(wf, 2) == pytest.approx(0.0)


class TestGazeDispersion:
    def test_log_of_mean_xy_sd(self):
        # x SD (ddof=0) of [0, 2] is 1, y SD is 0 -> log((1 + 0) / 2).
        wf = pd.DataFrame({"x": [0, 2], "y": [0, 0]})
        assert gaze_dispersion(wf) == pytest.approx(np.log(0.5))

    def test_zero_spread_is_nan_not_minus_inf(self):
        wf = pd.DataFrame({"x": [1, 1], "y": [1, 1]})
        assert np.isnan(gaze_dispersion(wf))

    def test_single_fixation_is_nan(self):
        assert np.isnan(gaze_dispersion(pd.DataFrame({"x": [1], "y": [1]})))


class TestSaccadeVelocity:
    def test_amplitude_over_duration_in_px_per_second(self):
        ws = _saccades([[0, 100, 100, 20]])  # 20 px in 0.1 s
        assert saccade_velocity(ws) == pytest.approx(200.0)

    def test_empty_is_nan(self):
        assert np.isnan(saccade_velocity(_saccades([])))

    def test_zero_duration_saccades_are_skipped_not_divided_by(self):
        ws = _saccades([[0, 100, 0, 20], [200, 300, 100, 20]])
        assert saccade_velocity(ws) == pytest.approx(200.0)

    def test_all_zero_duration_is_nan(self):
        assert np.isnan(saccade_velocity(_saccades([[0, 100, 0, 20]])))


class TestSaccadeAmplitudeSd:
    def test_needs_two_saccades(self):
        assert np.isnan(saccade_amplitude_sd(_saccades([[0, 1, 10, 5]])))

    def test_identical_amplitudes_have_no_spread(self):
        ws = _saccades([[0, 1, 10, 5], [10, 11, 10, 5]])
        assert saccade_amplitude_sd(ws) == pytest.approx(0.0)

    def test_varied_amplitudes_have_spread(self):
        ws = _saccades([[0, 1, 10, 2], [10, 11, 10, 8]])
        assert saccade_amplitude_sd(ws) == pytest.approx(np.std([2, 8], ddof=1))


class TestSaccadePeakVelocity:
    def test_uses_raw_samples_not_the_mean_speed(self):
        # One saccade over [0, 100] ms: a 100 px jump in the first 10 ms, then
        # a still second -- mean speed would be 1000 px/s, the peak is 10000.
        ws = _saccades([[0, 100, 100, 100]])
        we = pd.DataFrame(
            {"rel_ms": [0.0, 10.0, 100.0], "gx": [0.0, 0.5, 0.5], "gy": [0.0, 0.0, 0.0]}
        )
        assert saccade_peak_velocity(ws, we, EYE_CFG) == pytest.approx(0.5 * 1920 / 0.01)

    def test_empty_inputs_are_nan(self):
        we = pd.DataFrame({"rel_ms": [], "gx": [], "gy": []})
        assert np.isnan(saccade_peak_velocity(_saccades([]), we, EYE_CFG))
        assert np.isnan(saccade_peak_velocity(_saccades([[0, 1, 10, 5]]), pd.DataFrame(), EYE_CFG))

    def test_saccade_with_too_few_samples_inside_is_skipped(self):
        ws = _saccades([[500, 600, 100, 10]])
        we = pd.DataFrame({"rel_ms": [0.0, 10.0], "gx": [0.0, 0.1], "gy": [0.0, 0.1]})
        assert np.isnan(saccade_peak_velocity(ws, we, EYE_CFG))


class TestLastSaccadeFeatures:
    keys: ClassVar[list[str]] = [
        "last_saccade_amplitude_px",
        "last_saccade_duration_ms",
        "last_saccade_velocity_px_s",
        "last_saccade_peak_velocity_px_s",
    ]

    def test_no_saccades_returns_all_nan_keys(self):
        result = last_saccade_features(_saccades([]), pd.DataFrame(), EYE_CFG)
        assert set(result) == set(self.keys)
        assert all(np.isnan(v) for v in result.values())

    def test_picks_the_latest_starting_saccade_not_the_last_row(self):
        ws = _saccades([[500, 600, 100, 30], [0, 100, 100, 10]])
        we = pd.DataFrame(
            {"rel_ms": [0.0, 100.0, 500.0, 600.0], "gx": [0.0, 0.1, 0.2, 0.3], "gy": [0.0] * 4}
        )
        result = last_saccade_features(ws, we, EYE_CFG)
        assert result["last_saccade_amplitude_px"] == 30
        assert result["last_saccade_duration_ms"] == 100
        assert result["last_saccade_velocity_px_s"] == pytest.approx(300.0)

    def test_zero_duration_gives_nan_mean_velocity_but_still_reports_amplitude(self):
        ws = _saccades([[0, 100, 0, 12]])
        result = last_saccade_features(ws, pd.DataFrame(), EYE_CFG)
        assert result["last_saccade_amplitude_px"] == 12
        assert np.isnan(result["last_saccade_velocity_px_s"])


class TestPupilTrend:
    def test_reports_mean_peak_and_slope(self):
        we = pd.DataFrame({"rel_ms": [0.0, 1000.0, 2000.0], "avg_pupil_diam": [3.0, 4.0, 5.0]})
        result = pupil_trend(we, lo=0.0)
        assert result["mean_pupil_diameter"] == pytest.approx(4.0)
        assert result["peak_pupil_diameter"] == pytest.approx(5.0)
        assert result["pupil_slope_per_s"] == pytest.approx(1.0)

    def test_missing_sentinel_is_excluded_not_averaged_in(self):
        # A 0.0 here means "no valid reading", so it must not drag the mean down.
        we = pd.DataFrame({"rel_ms": [0.0, 1000.0], "avg_pupil_diam": [4.0, 0.0]})
        result = pupil_trend(we, lo=0.0, missing=0.0)
        assert result["mean_pupil_diameter"] == pytest.approx(4.0)
        assert result["peak_pupil_diameter"] == pytest.approx(4.0)

    def test_all_missing_is_nan(self):
        we = pd.DataFrame({"rel_ms": [0.0, 1.0], "avg_pupil_diam": [0.0, 0.0]})
        result = pupil_trend(we, lo=0.0, missing=0.0)
        assert all(np.isnan(v) for v in result.values())

    def test_single_sample_has_no_slope(self):
        we = pd.DataFrame({"rel_ms": [0.0], "avg_pupil_diam": [4.0]})
        result = pupil_trend(we, lo=0.0)
        assert result["mean_pupil_diameter"] == pytest.approx(4.0)
        assert np.isnan(result["pupil_slope_per_s"])

    def test_repeated_timestamps_have_no_slope(self):
        we = pd.DataFrame({"rel_ms": [0.0, 0.0], "avg_pupil_diam": [3.0, 5.0]})
        result = pupil_trend(we, lo=0.0)
        assert result["mean_pupil_diameter"] == pytest.approx(4.0)
        assert np.isnan(result["pupil_slope_per_s"])


class TestBlinkRate:
    def test_counts_onsets_only(self):
        # valid -> valid -> invalid -> valid is a single blink onset.
        we = pd.DataFrame({"eye_validities": [3, 3, 1, 3]})
        assert blink_rate(we, 2) == pytest.approx(0.5)

    def test_a_blink_already_underway_at_the_first_sample_does_not_count(self):
        # No observed predecessor means no observable onset for the first sample.
        we = pd.DataFrame({"eye_validities": [1, 1, 3]})
        assert blink_rate(we, 1) == 0.0

    def test_repeated_invalid_samples_count_once(self):
        we = pd.DataFrame({"eye_validities": [3, 1, 1, 1]})
        assert blink_rate(we, 1) == 1.0

    def test_always_valid_is_zero(self):
        we = pd.DataFrame({"eye_validities": [3, 3, 3]})
        assert blink_rate(we, 1) == 0.0

    def test_empty_is_nan(self):
        assert np.isnan(blink_rate(pd.DataFrame({"eye_validities": []}), 1))
