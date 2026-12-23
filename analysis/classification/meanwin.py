
from __future__ import annotations

import copy

import pandas as pd
from classification.features import build_events, build_features
from classification.stepwin import build_interval, classify_interval


def meanwin_windows(hva_cfg: dict) -> tuple[list[int], list[float]]:
    """Time windows equivalent to k steps (k from meanwin_steps): k * mean seconds per step."""
    step_s = hva_cfg.get("meanwin_step_s", 1.07)
    ks = hva_cfg.get("meanwin_steps", list(range(1, 11)))
    return ks, [round(k * step_s, 2) for k in ks]


def meanwin_tag(hva_cfg: dict) -> str:
    """File tag for the k range, e.g. "meanwin_k8-10", so runs over different k
    don't overwrite each other."""
    ks, _ = meanwin_windows(hva_cfg)
    return f"meanwin_k{min(ks)}-{max(ks)}"


def run_one_interval(cfg: dict, interval: int) -> tuple[str, dict[str, pd.DataFrame]]:
    """Time-window pipeline (windows = k * mean step duration), auto help every
    `interval` actions. Returns the output (suffix, tables) pair the caller writes."""
    cfg = copy.deepcopy(cfg)
    ks, windows = meanwin_windows(cfg["info_request"])
    cfg["info_request"].update(auto_interval_steps=interval, windows_s=windows)
    suffix = f"{meanwin_tag(cfg['info_request'])}_auto{interval}"
    features_df = build_interval(cfg, suffix, build_events, build_features)
    return suffix, classify_interval(
        cfg,
        interval,
        suffix,
        features_df,
        win_col="window_s",
        equiv=dict(zip(windows, ks, strict=True)),
    )


def run(cfg: dict) -> list[tuple[str, dict[str, pd.DataFrame]]]:
    """Time-window counterpart of stepwin.run: same classifiers, but windows are
    k * meanwin_step_s seconds, so they line up with the step windows by duration
    rather than by action count. Runs once per stepwin_auto_intervals value and
    returns the (suffix, tables) pairs the caller writes."""
    hva_cfg = cfg["info_request"]
    intervals = hva_cfg.get("stepwin_auto_intervals", [hva_cfg["auto_interval_steps"]])
    parts = [run_one_interval(cfg, iv) for iv in intervals]
    all_results = pd.concat(
        [tables["classifier_results"] for _, tables in parts], ignore_index=True
    )
    parts.append(
        (
            f"{meanwin_tag(hva_cfg)}_all_intervals",
            {"classifier_results": all_results},
        )
    )
    return parts
