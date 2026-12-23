import numpy as np
import pandas as pd
from igaze.detectors import fixation_detection, saccade_detection

from .gaze_window_stats import (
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

"The reason we used this: https://link.springer.com/article/10.3758/s13428-013-0422-2"


def _preprocess_eye(eye_df: pd.DataFrame, eye_cfg: dict):
    """Preprocess eye-tracking DataFrame and return (df, x, y, time) arrays."""
    x_col = eye_cfg["x_col"]
    y_col = eye_cfg["y_col"]
    time_col = eye_cfg["time_col"]

    eye_df = eye_df.copy()
    eye_df[time_col] = (eye_df[time_col] - eye_df[time_col].iloc[0]) * 1000.0
    eye_df = eye_df.dropna(subset=[x_col, y_col])
    eye_df[x_col] = eye_df[x_col] * eye_cfg["screen_w"]
    eye_df[y_col] = eye_df[y_col] * eye_cfg["screen_h"]

    x = eye_df[x_col].to_numpy(dtype=float)
    y = eye_df[y_col].to_numpy(dtype=float)
    time = eye_df[time_col].to_numpy(dtype=float)
    return eye_df, x, y, time


def _detect_fixations(x, y, time, eye_cfg: dict, fix_cfg: dict) -> pd.DataFrame:
    """Run the igaze I-VT fixation detector and return fix_cfg["columns"] rows."""
    _, Efix = fixation_detection(
        x=x,
        y=y,
        time=time,
        missing=eye_cfg["missing"],
        maxdist=fix_cfg["maxdist"],
        mindur=fix_cfg["mindur"],
    )
    return pd.DataFrame(Efix or [], columns=fix_cfg["columns"])


def _detect_saccades(x, y, time, eye_cfg: dict, sac_cfg: dict) -> pd.DataFrame:
    """Run the igaze velocity-threshold saccade detector.

    Adds saccade_id and amplitude (px) to the detector's endpoints, and returns
    sac_cfg["columns"] with no rows when nothing crossed the thresholds.
    """
    _, end_saccades = saccade_detection(
        x,
        y,
        time,
        missing=eye_cfg["missing"],
        minlen=sac_cfg["minlen"],
        maxvel=sac_cfg["maxvel"],
        maxacc=sac_cfg["maxacc"],
    )
    raw_cols = [
        "start_ms",
        "end_ms",
        "duration_ms",
        "x_start",
        "y_start",
        "x_end",
        "y_end",
    ]
    sac_df = pd.DataFrame(end_saccades or [], columns=raw_cols)

    if not sac_df.empty:
        sac_df.insert(0, "saccade_id", sac_df.index + 1)
        sac_df["amplitude"] = np.hypot(
            sac_df["x_end"] - sac_df["x_start"],
            sac_df["y_end"] - sac_df["y_start"],
        )
    else:
        sac_df = pd.DataFrame(columns=sac_cfg["columns"])
    return sac_df


def run_eyetracking(eye_df: pd.DataFrame, cfg: dict) -> dict:
    """Run fixation and saccade detection for a single trial.

    Returns:
        {"fixations": DataFrame, "saccades": DataFrame}
    """
    fix_cfg = cfg.get("fixation", {})
    sac_cfg = cfg.get("saccade", {})

    if eye_df is None or eye_df.empty:
        return {
            "fixations": pd.DataFrame(columns=fix_cfg["columns"]),
            "saccades": pd.DataFrame(columns=sac_cfg["columns"]),
        }

    eye_cfg = cfg.get("eyetracker", {})
    _, x, y, time = _preprocess_eye(eye_df, eye_cfg)

    return {
        "fixations": _detect_fixations(x, y, time, eye_cfg, fix_cfg),
        "saccades": _detect_saccades(x, y, time, eye_cfg, sac_cfg),
    }


def valid_pupil_samples(eye_df: pd.DataFrame, eye_cfg: dict) -> pd.Series:
    """Return the valid pupil-diameter samples from raw eye data.

    Invalid samples are recorded as `eye_cfg["missing"]` (0.0), not NaN, so
    they are removed here; otherwise they would be averaged in as real
    (near-zero) pupil readings.

    Args:
        eye_df: Raw eye-tracker samples.
        eye_cfg: The `eyetracker` config section (uses `pupil_col`, `missing`).

    Returns:
        Numeric pupil diameters (empty if the column is absent or no sample is valid).
    """
    pupil_col = eye_cfg.get("pupil_col")
    if eye_df.empty or not pupil_col or pupil_col not in eye_df.columns:
        return pd.Series(dtype=float)
    pupil = pd.to_numeric(eye_df[pupil_col], errors="coerce")
    return pupil.replace(eye_cfg.get("missing", 0.0), np.nan).dropna()


def mean_pupil_diameter(pupil: pd.Series) -> float | None:
    """Mean pupil diameter over valid samples.

    Args:
        pupil: Valid pupil samples, as returned by `valid_pupil_samples`.

    Returns:
        The mean diameter, or None when there is no valid sample.
    """
    if pupil.empty:
        return None
    return float(pupil.mean())


def build_eye_features(
    fix_df: pd.DataFrame,
    sac_df: pd.DataFrame,
    eye_df: pd.DataFrame,
    eye_cfg: dict,
) -> dict:
    """Build eye-tracking feature dict from fixations, saccades, and raw eye data."""
    pupil = valid_pupil_samples(eye_df, eye_cfg)
    mean_pupil = mean_pupil_diameter(pupil)
    std_pupil = float(pupil.std()) if not pupil.empty else None

    return {
        "n_fixations": len(fix_df),
        "mean_fixation_dur_ms": float(fix_df["duration_ms"].mean())
        if not fix_df.empty
        else None,
        "max_fixation_dur_ms": float(fix_df["duration_ms"].max())
        if not fix_df.empty
        else None,
        "total_fixation_dur_ms": float(fix_df["duration_ms"].sum())
        if not fix_df.empty
        else None,
        "n_saccades": len(sac_df),
        "mean_saccade_dur_ms": float(sac_df["duration_ms"].mean())
        if not sac_df.empty
        else None,
        "mean_saccade_amp_px": float(sac_df["amplitude"].mean())
        if not sac_df.empty
        else None,
        "saccades_total_duration_ms": float(sac_df["duration_ms"].sum())
        if not sac_df.empty
        else None,
        "mean_pupil_diam": mean_pupil,
        "std_pupil_diam": std_pupil,
    }


def kinematics(
    cfg: dict, wf: pd.DataFrame, ws: pd.DataFrame, we: pd.DataFrame, lo: float, w: float
) -> dict:
    """AOI-free gaze features for one [lo, event) window of one event.

    wf/ws/we are the window's fixations, saccades and raw eye samples; w is the
    window length in seconds the rates are normalized by, and lo the window start
    in ms used for the pupil slope.

    classification/features.py and general_gaze_features.py each carried a copy of
    this dictionary; they computed the identical feature set, so they share this one.
    """
    eye_feats = build_eye_features(wf, ws, we, cfg["eyetracker"])
    n_fix, n_sacc = eye_feats["n_fixations"], eye_feats["n_saccades"]
    return {
        "fixation_rate_hz": event_rate(n_fix, w),
        "mean_fixation_dur_ms": eye_feats["mean_fixation_dur_ms"],
        "max_fixation_dur_ms": eye_feats["max_fixation_dur_ms"],
        "fixation_dwell_fraction": fixation_dwell_fraction(
            eye_feats["total_fixation_dur_ms"], n_fix, w
        ),
        "dwell_time_ms": eye_feats["total_fixation_dur_ms"],
        "n_saccades": n_sacc,
        "saccade_rate_hz": event_rate(n_sacc, w),
        "mean_saccade_dur_ms": eye_feats["mean_saccade_dur_ms"],
        "mean_saccade_amp_px": eye_feats["mean_saccade_amp_px"],
        "saccade_velocity_px_s": saccade_velocity(ws),
        "peak_saccade_velocity_px_s": saccade_peak_velocity(ws, we, cfg["eyetracker"]),
        "saccade_amp_sd_px": saccade_amplitude_sd(ws),
        "std_pupil_diam": eye_feats["std_pupil_diam"],
        "gaze_dispersion_px": gaze_dispersion(wf),
        "scanpath_length_rate_px_s": scanpath_length_rate(wf, w),
        "blink_rate_hz": blink_rate(we, w),
        **last_saccade_features(ws, we, cfg["eyetracker"]),
        **pupil_trend(we, lo, missing=cfg["eyetracker"].get("missing", 0.0)),
    }
