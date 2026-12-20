from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from features.event_windows import load_run
from features.eye_tracking_features import build_eye_features
from features.game_steps import (
    EVENT_KEYS,
    action_timestamps,
    matched_random_negatives,
    trial_event_timeline,
    validate_eye_origin,
    window_slice,
)
from features.gaze_entropy import build_transition_matrix, regroup_obj_type
from features.gaze_entropy import gte as compute_gte
from features.gaze_entropy import sge as compute_sge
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


def build_events_core(cfg: dict, windows: list, get_lo) -> pd.DataFrame:
    """Shared event/window-label loop behind build_events() and
    classification.stepwin.build_events_steps() -- the two only differ in
    how a window's start (`lo`, in ms) is derived from `w`, which is up to
    `get_lo(step_ts, eye_min, event_rel_ms, event_step, w) -> lo`.
    """
    hva_cfg = cfg["info_request"]
    exclude = set(hva_cfg.get("exclude_participants", []))
    group = hva_cfg.get(
        "expertise_filter"
    )  # None = everyone; "expert"/"novice" = only that group
    expertise = cfg.get("expertise", {})
    llm_trials = hva_cfg.get("llm_trials", ["gemini", "openai"])  # pooled, not split
    min_fix = hva_cfg.get("min_fixations", 2)
    interval = hva_cfg["auto_interval_steps"]
    groups = cfg["entropy_groups"]
    gte_types = list(groups.keys())

    processed = Path(cfg["paths"]["processed"])
    fix_all = pd.read_csv(processed / "object_aoi_fixations.csv")
    fix_all["obj_type_grouped"] = fix_all["obj_type"].apply(
        lambda t: regroup_obj_type(t, groups)
    )

    rows = []
    timelines = {}
    rng = np.random.RandomState(hva_cfg.get("random_state", 42))
    with pd.HDFStore(str(processed / "data.h5"), mode="r") as store:
        keys = store.keys()
        for gk in [k for k in keys if k.endswith("/game")]:
            _, sid, trial, run_dir, _ = gk.split("/")
            if sid in exclude or trial not in llm_trials:
                continue
            if group and expertise.get(sid, "unknown") != group:
                continue
            ek = f"/{sid}/{trial}/{run_dir}/eye_tracking"
            if ek not in keys:
                continue
            run_num = int(run_dir.replace("run_", ""))

            sub_fix = fix_all[
                (fix_all["subject"] == sid)
                & (fix_all["trial"] == trial)
                & (fix_all["run"] == run_num)
            ]
            if sub_fix.empty:
                continue
            loaded = load_run(store, sid, trial, run_num)
            if loaded is None:
                continue
            game, _, eye_min = loaded
            validate_eye_origin(sub_fix, eye_min)
            step_ts = action_timestamps(game)

            trial_key = (sid, trial)
            if trial_key not in timelines:
                timelines[trial_key] = trial_event_timeline(
                    store, gk, interval
                )
            timeline = timelines[trial_key]
            events = timeline[
                timeline["timestamp"].between(
                    game["timestamp"].min(), game["timestamp"].max()
                )
            ]
            if hva_cfg.get("negatives") == "matched_random":
                events = matched_random_negatives(
                    events, timeline["step"].to_numpy(), step_ts, rng
                )
            for _, ev in events.iterrows():
                event_rel_ms = (ev["timestamp"] - eye_min) * 1000.0
                for w in windows:
                    lo = get_lo(
                        step_ts, eye_min, event_rel_ms, ev["step"], w, label=ev["label"]
                    )
                    if not np.isfinite(lo) or lo < 0 or lo >= event_rel_ms:
                        continue
                    sub_fix_win = window_slice(sub_fix, "start_ms", lo, event_rel_ms)
                    win_fix = sub_fix_win[
                        sub_fix_win["obj_type_grouped"].isin(gte_types)
                    ]
                    n_fix = len(win_fix)
                    if n_fix >= min_fix:
                        win_grouped = win_fix[
                            ["obj_type_grouped", "duration_ms"]
                        ].rename(columns={"obj_type_grouped": "obj_type"})
                        sge = compute_sge(win_grouped)
                        gte = compute_gte(
                            build_transition_matrix(win_grouped, gte_types)
                        )
                    else:
                        sge, gte = None, None
                    rows.append(
                        {
                            "subject": sid,
                            "trial": trial,
                            "run": run_num,
                            "step": int(ev["step"]),
                            "label": int(ev["label"]),
                            "window": w,
                            "event_timestamp": float(ev["timestamp"]),
                            "event_basis": ev["event_basis"],
                            "sge": sge,
                            "gte": gte,
                        }
                    )

    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=EVENT_KEYS)


def build_pause_events(cfg: dict) -> pd.DataFrame:
    """One row per pause (gap between consecutive actions) of at least tau, for
    each tau in pause_taus. The window is the first tau seconds of the pause.
    Request = the pause ends in an Alt press, non-request = it ends in the next
    action."""
    hva_cfg, rows = cfg["info_request"], []
    with pd.HDFStore(
        str(Path(cfg["paths"]["processed"]) / "data.h5"), mode="r"
    ) as store:
        keys = store.keys()
        for gk in [k for k in keys if k.endswith("/game")]:
            _, sid, trial, run_dir, _ = gk.split("/")
            if (
                sid in hva_cfg.get("exclude_participants", [])
                or trial not in hva_cfg["llm_trials"]
                or gk.replace("/game", "/eye_tracking") not in keys
            ):
                continue
            game = store[gk].copy()
            game["timestamp"] = pd.to_numeric(game["timestamp"], errors="coerce")
            a = action_timestamps(game)
            steps, a = a.index.to_numpy(), a.to_numpy()
            alt = game["alt_pressed"].isin([True, 1, "true", "True"])
            press = game.loc[alt & ~alt.shift(fill_value=False), "timestamp"].to_numpy()
            after = np.full(
                len(a), np.nan
            )  # seconds from the last action to the first Alt press in its pause
            for p, i in zip(press, np.searchsorted(a, press, side="right") - 1, strict=True):
                if i >= 0 and np.isnan(after[i]):
                    after[i] = p - a[i]
            gap = np.append(a[1:], np.inf) - a
            for tau in hva_cfg["pause_taus"]:
                for label, mask in (
                    (1, after >= tau),
                    (0, np.isnan(after) & (gap >= tau) & np.isfinite(gap)),
                ):
                    rows.append(
                        pd.DataFrame(
                            {
                                "subject": sid,
                                "trial": trial,
                                "run": int(run_dir.replace("run_", "")),
                                "step": steps[mask].astype(int),
                                "label": label,
                                "window": tau,
                                "event_timestamp": a[mask] + tau,
                                "event_basis": "pause",
                            }
                        )
                    )
    return (
        pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=EVENT_KEYS)
    )


def build_events(cfg: dict) -> pd.DataFrame:
    """One row per help event x time window for the info-request classifiers.

    The window is the last `windows_s` seconds before the event, shifted earlier
    by lead_s for Alt presses only (so the press moment itself is never used).
    Window validity is checked later, in build_features.
    """
    windows = cfg["info_request"]["windows_s"]
    lead_ms = (
        cfg["info_request"].get("lead_s", 0) * 1000.0
    )  # Alt only: window ends lead_s before the press
    return build_events_core(
        cfg,
        windows,
        get_lo=lambda step_ts, eye_min, event_rel_ms, event_step, w, label=None: (
            event_rel_ms - (lead_ms if label == 1 else 0.0) - w * 1000.0
        ),
    )


# ---------------------------------------------------------------------------
# 2. New-feature building blocks (no existing function covers these)
# ---------------------------------------------------------------------------


def dwell_fractions(wf: pd.DataFrame, group_names: list[str]) -> dict:
    """Share of the looked-at time spent on each entropy_groups category.

    Renormalized over the listed groups only, so the fractions always sum to 1
    and gaze outside them is not counted. pct_duration_by_group is the variant
    that divides by the full window length instead.
    """
    grouped = wf[wf["obj_type"].isin(group_names)]
    total = grouped["duration_ms"].sum()
    if total <= 0 or grouped.empty:
        return {f"{g.lower()}_dwell_fraction": np.nan for g in group_names}
    by_type = grouped.groupby("obj_type")["duration_ms"].sum()
    return {
        f"{g.lower()}_dwell_fraction": by_type.get(g, 0.0) / total for g in group_names
    }


def pct_duration_by_group(wf: pd.DataFrame, w: int, group_names: list[str]) -> dict:
    """Fraction of the whole window's duration spent looking at each
    entropy_groups category (victim+fake_victim as one "Victim" group, etc.
    -- same grouping dwell_fractions uses). Unlike dwell_fractions, these
    don't renormalize to sum to 1 -- idle/untracked gaze time isn't
    redistributed -- and an absent group is 0.0 (it simply wasn't looked
    at), not NaN."""
    if wf.empty:
        return {f"{g.lower()}_pct_dur": 0.0 for g in group_names}
    by_group = wf.groupby("obj_type")["duration_ms"].sum()
    return {
        f"{g.lower()}_pct_dur": by_group.get(g, 0.0) / (w * 1000.0) for g in group_names
    }


def fixation_stats_by_group(wf: pd.DataFrame, group_names: list[str]) -> dict:
    """Per entropy_groups category, fixation count and mean duration."""
    stats = {}
    for g in group_names:
        on_group = wf[wf["obj_type"] == g]
        stats[f"{g.lower()}_n_fixations"] = len(on_group)
        stats[f"{g.lower()}_mean_fixation_dur_ms"] = (
            float(on_group["duration_ms"].mean()) if not on_group.empty else np.nan
        )
    return stats


def saccade_stats_by_group(
    ws: pd.DataFrame, wf: pd.DataFrame, group_names: list[str]
) -> dict:
    """Per entropy_groups category, saccade count, mean amplitude, and mean
    velocity. Saccades carry no AOI label of their own, so each is
    attributed to the group of the fixation it lands on -- the first
    fixation starting at or after the saccade ends."""
    keys = [
        f"{g.lower()}_{suffix}"
        for g in group_names
        for suffix in (
            "n_saccades",
            "mean_saccade_amp_px",
            "mean_saccade_velocity_px_s",
        )
    ]
    if ws.empty or wf.empty:
        return {k: (0 if k.endswith("n_saccades") else np.nan) for k in keys}

    saccades_by_end = ws.sort_values("end_ms")
    fixations_by_start = (
        wf[["start_ms", "obj_type"]]
        .rename(columns={"start_ms": "landing_fixation_start_ms"})
        .sort_values("landing_fixation_start_ms")
    )
    landed_on = pd.merge_asof(
        saccades_by_end,
        fixations_by_start,
        left_on="end_ms",
        right_on="landing_fixation_start_ms",
        direction="forward",
    )

    stats = {}
    for g in group_names:
        on_group = landed_on[landed_on["obj_type"] == g]
        stats[f"{g.lower()}_n_saccades"] = len(on_group)
        stats[f"{g.lower()}_mean_saccade_amp_px"] = (
            float(on_group["amplitude"].mean()) if not on_group.empty else np.nan
        )
        stats[f"{g.lower()}_mean_saccade_velocity_px_s"] = (
            saccade_velocity(on_group) if not on_group.empty else np.nan
        )
    return stats


def aoi_transition_rate(wf: pd.DataFrame, w: int) -> float:
    """How often consecutive fixations land on a different obj_type, per second."""
    if len(wf) < 2:
        return np.nan
    seq = wf["obj_type"].tolist()
    n_trans = sum(1 for a, b in itertools.pairwise(seq) if a != b)
    return n_trans / w


def last_aoi_fixated(wf: pd.DataFrame, group_names: list[str]) -> dict:
    """One-hot of which entropy_groups category the last fixation in the window
    landed on -- e.g. last_aoi_interface=1 means they were looking at the
    chat/info panel right before the event."""
    if wf.empty:
        return {f"last_aoi_{g.lower()}": np.nan for g in group_names}
    last = wf.iloc[-1]["obj_type"]
    return {f"last_aoi_{g.lower()}": float(g == last) for g in group_names}


def dwell_diff(dwell: dict, group_a: str, group_b: str) -> float:
    """Dwell-fraction difference between two competing AOI groups, e.g. how much
    more time went to Interface (chat/info) than Victim right before the event."""
    a, b = (
        dwell.get(f"{group_a.lower()}_dwell_fraction"),
        dwell.get(f"{group_b.lower()}_dwell_fraction"),
    )
    if (
        a is None
        or b is None
        or (isinstance(a, float) and np.isnan(a))
        or (isinstance(b, float) and np.isnan(b))
    ):
        return np.nan
    return a - b


def last_transition(wf: pd.DataFrame, group: str) -> dict:
    """Direction of the most recent AOI switch relative to one group (default
    Interface): did the last fixation-to-fixation jump move into that group, or
    out of it? Both are 0 if the last two fixations stayed in the same AOI."""
    key_to, key_from = (
        f"last_transition_to_{group.lower()}",
        f"last_transition_from_{group.lower()}",
    )
    if len(wf) < 2:
        return {key_to: np.nan, key_from: np.nan}
    prev, last = wf.iloc[-2]["obj_type"], wf.iloc[-1]["obj_type"]
    if prev == last:
        return {key_to: 0.0, key_from: 0.0}
    return {key_to: float(last == group), key_from: float(prev == group)}


def revisit_count(wf: pd.DataFrame) -> float:
    """How many times gaze re-enters an AOI category it had already left within
    the window (e.g. Victim -> Interface -> Victim counts as 1 revisit)."""
    if wf.empty:
        return np.nan
    seq = wf["obj_type"].tolist()
    collapsed = [seq[0]] + [t for prev, t in itertools.pairwise(seq) if t != prev]
    counts = pd.Series(collapsed).value_counts()
    return float((counts - 1).clip(lower=0).sum())


def recent_dwell_fractions(
    wf: pd.DataFrame, group_names: list[str], lo: float, w: int, recent_window_s: float
) -> dict:
    """Dwell fractions over the last `recent_window_s` of the window, under both naming schemes
    (`recent_<group>_dwell_fraction` and `<group>_recent_dwell_fraction`)."""
    recent_lo = lo + (w - min(recent_window_s, w)) * 1000.0
    per_group = dwell_fractions(wf[wf["start_ms"] >= recent_lo], group_names)
    return {
        **{f"recent_{k}": v for k, v in per_group.items()},
        **{
            k.replace("_dwell_fraction", "_recent_dwell_fraction"): v
            for k, v in per_group.items()
        },
    }


# ---------------------------------------------------------------------------
# 3. Per-window feature assembly
# ---------------------------------------------------------------------------


def kinematics(
    cfg: dict, wf: pd.DataFrame, ws: pd.DataFrame, we: pd.DataFrame, lo: float, w: float
) -> dict:
    """AOI-free window features: fixation, saccade, pupil and gaze-spread kinematics."""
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


def window_features(
    cfg: dict,
    wf: pd.DataFrame,
    ws: pd.DataFrame,
    we: pd.DataFrame,
    lo: float,
    w: int,
    group_names: list[str],
) -> dict:
    """kinematics + AOI features. Dwell/transition/revisit/last-AOI use only the configured
    groups (wf_aoi, so background gaze is not an AOI); pct_dur and the rest use the full `wf`."""
    wf_aoi = wf[wf["obj_type"].isin(group_names)]
    dwell = dwell_fractions(wf_aoi, group_names)
    return {
        **kinematics(cfg, wf, ws, we, lo, w),
        "aoi_transition_rate_hz": aoi_transition_rate(wf_aoi, w),
        "revisit_count": revisit_count(wf_aoi),
        "dwell_diff_interface_victim": dwell_diff(dwell, "Interface", "Victim"),
        **dwell,
        **last_aoi_fixated(wf_aoi, group_names),
        **last_transition(wf_aoi, "Interface"),
        **recent_dwell_fractions(
            wf, group_names, lo, w, cfg["info_request"].get("recent_window_s", 2)
        ),
        **pct_duration_by_group(wf, w, group_names),
        **fixation_stats_by_group(wf, group_names),
        **saccade_stats_by_group(ws, wf, group_names),
    }


def build_features_core(
    cfg: dict, events_df: pd.DataFrame, compute_window, aoi: bool = True
) -> pd.DataFrame:
    """Shared per-event feature-window loop behind build_features() and
    classification.stepwin.build_features_steps() -- the two only differ
    in how a row's (lo, event_rel_ms, window-features-w-arg) triple is
    derived, which is up to `compute_window(step_ts, eye_min, step, w, event_ts) ->
    (lo, event_rel_ms, w_arg) | None` (None skips the row).
    """
    groups = cfg["entropy_groups"]
    group_names = list(groups)
    processed = Path(cfg["paths"]["processed"])
    if aoi:
        fix_all = pd.read_csv(processed / "object_aoi_fixations.csv")
        fix_all["obj_type"] = fix_all["obj_type"].apply(
            lambda t: regroup_obj_type(t, groups)
        )

    rows = []
    with pd.HDFStore(str(processed / "data.h5"), mode="r") as store:
        keys = store.keys()
        for (sid, trial, run_num), sub_events in events_df.groupby(
            ["subject", "trial", "run"]
        ):
            run_dir = f"run_{run_num}"
            gk, ek = (
                f"/{sid}/{trial}/{run_dir}/game",
                f"/{sid}/{trial}/{run_dir}/eye_tracking",
            )
            if gk not in keys or ek not in keys:
                continue

            game = store[gk].copy()
            game["timestamp"] = pd.to_numeric(game["timestamp"], errors="coerce")
            game["step_count"] = pd.to_numeric(game["step_count"], errors="coerce")
            eye = store[ek].copy()
            if game.empty or eye.empty:
                continue
            eye["timestamp"] = pd.to_numeric(eye["timestamp"], errors="coerce")
            eye_min = eye["timestamp"].min()
            eye["rel_ms"] = (eye["timestamp"] - eye_min) * 1000.0

            sub_fix = (
                fix_all[
                    (fix_all["subject"] == sid)
                    & (fix_all["trial"] == trial)
                    & (fix_all["run"] == run_num)
                ]
                if aoi
                else pd.read_csv(
                    processed / sid / trial / f"run_{run_num}_fixations.csv"
                )
            ).sort_values("start_ms")

            sacc_path = processed / sid / trial / f"run_{run_num}_saccades.csv"
            if not sacc_path.exists():
                raise FileNotFoundError(f"Missing {sacc_path}; rerun extract_features.")
            sacc = pd.read_csv(sacc_path)

            validate_eye_origin(sub_fix, eye_min)
            validate_eye_origin(sacc, eye_min)
            step_ts = action_timestamps(game)

            for _, ev in sub_events.iterrows():
                step, label, w = ev["step"], ev["label"], ev["window"]
                window = compute_window(
                    step_ts, eye_min, step, w, ev["event_timestamp"], label=label
                )
                if window is None:
                    continue
                lo, event_rel_ms, w_arg = window
                if not np.isfinite(lo) or lo < 0 or lo >= event_rel_ms:
                    continue

                wf = window_slice(sub_fix, "start_ms", lo, event_rel_ms)
                ws = window_slice(sacc, "start_ms", lo, event_rel_ms)
                we = window_slice(eye, "rel_ms", lo, event_rel_ms)

                rows.append(
                    {
                        "subject": sid,
                        "trial": trial,
                        "run": run_num,
                        "step": int(step),
                        "label": int(label),
                        "window": w,
                        "event_timestamp": float(ev["event_timestamp"]),
                        **(
                            window_features(cfg, wf, ws, we, lo, w_arg, group_names)
                            if aoi
                            else kinematics(cfg, wf, ws, we, lo, w_arg)
                        ),
                    }
                )

    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=EVENT_KEYS)


def build_features(
    cfg: dict, events_df: pd.DataFrame, aoi: bool = True
) -> pd.DataFrame:
    """Per-event gaze features for every row of events_df.

    Args:
        events_df: Rows from build_events / build_pause_events.
        aoi: When True, fixations come from the AOI-labeled
            object_aoi_fixations.csv and AOI features are computed; when False,
            each run's own fixation CSV is used and only eye-movement kinematics
            are returned.
    """
    lead_ms = cfg["info_request"].get("lead_s", 0) * 1000.0

    def compute_window(step_ts, eye_min, step, w, ts, label=None):
        """(lo, event_ms, w) in ms since eye start; Alt windows end lead_s early."""
        end_ms = (ts - eye_min) * 1000.0 - (lead_ms if label == 1 else 0.0)
        return end_ms - w * 1000.0, end_ms, w

    return build_features_core(cfg, events_df, compute_window, aoi)
