
from __future__ import annotations

from pathlib import Path

import pandas as pd

from features.eye_tracking_features import kinematics
from features.game_steps import EVENT_KEYS
from features.event_windows import event_windows, key_row, llm_runs, run_events, time_window
from utils import processed_dir


def build_events(cfg: dict) -> pd.DataFrame:
    """One row per help event x time window. Window validity is checked later, in build_features."""
    req_cfg = cfg["info_request"]
    windows = req_cfg["windows_s"]
    interval = req_cfg["auto_interval_steps"]

    rows, timelines = [], {}
    h5_path = Path(cfg["paths"]["processed"]) / "data.h5"
    with pd.HDFStore(str(h5_path), mode="r") as store:
        for sid, trial, run, gk in llm_runs(store, cfg):
            game = store[gk]
            for _, ev in run_events(store, gk, game, interval, timelines).iterrows():
                for w in windows:
                    rows.append({
                        **key_row(sid, trial, run, ev["step"], ev["label"], w, ev["timestamp"]),
                        "event_basis": ev["event_basis"],
                    })

    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=EVENT_KEYS)


# ---------------------------------------------------------------------------
# Per-window feature assembly (AOI-free only -- raw kinematics)
# ---------------------------------------------------------------------------

def build_features(cfg: dict, events_df: pd.DataFrame) -> pd.DataFrame:
    """Time-window features from each run's own fixation CSV (no AOI labels needed)."""
    processed = Path(cfg["paths"]["processed"])

    def run_fixations(sid, trial, run):
        path = processed / sid / trial / f"run_{run}_fixations.csv"
        return pd.read_csv(path).sort_values("start_ms") if path.exists() else None

    rows = [
        {**keys, **kinematics(cfg, wf, ws, we, lo, w)}
        for keys, wf, ws, we, lo, w in event_windows(
            cfg, events_df, time_window, run_fixations
        )
    ]
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=EVENT_KEYS)


def build_features_dataset(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the AOI-free events + features tables and save them to CSV.

    Returns (events_df, features_df). Output names come from
    info_request.general_events_file / general_features_file.

    This is the event_windows-based sibling of
    classification.classifier.build_features_dataset(cfg, general=True), which
    routes through classification/features.py and additionally computes the
    AOI-grouped SGE/GTE columns. Nothing imports this module: main.py's
    general_gaze_features block runs that other one, which writes the same two
    files.
    """
    processed = processed_dir(cfg, "features")
    req_cfg = cfg["info_request"]

    events_df = build_events(cfg)
    events_out = processed / req_cfg.get("general_events_file", "general_gaze_events.csv")
    events_df.to_csv(events_out, index=False)
    print(f"Saved {len(events_df)} rows -> {events_out}")

    features_df = events_df.merge(
        build_features(cfg, events_df), on=EVENT_KEYS, how="left"
    )
    features_out = processed / req_cfg.get(
        "general_features_file", "general_gaze_features.csv"
    )
    features_df.to_csv(features_out, index=False)
    print(f"Saved {len(features_df)} rows -> {features_out}")

    return events_df, features_df
