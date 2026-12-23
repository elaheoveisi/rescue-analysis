

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from classification.features import build_features_core
from model.alt_only_reward import STAGES, run_actions, stage_bounds

REWARDS = ["net_reward_per_action", "positive_reward_per_action", "penalty_per_action"]
STAGE_PAIRS = [("early", "middle"), ("middle", "late"), ("early", "late")]
RUN_KEYS = ["subject", "trial", "run", "step"]


def stage_segments(cfg: dict) -> pd.DataFrame:
    """One row per run x stage: start time, duration (window, s) and reward sums.

    step holds the stage index, so the rows can go to build_features_core.
    """
    ir, sa = cfg["info_request"], cfg["stage_anova"]
    trials = [*ir["llm_trials"], sa["no_llm_trial"]]
    exclude = set(ir["exclude_participants"])
    rows = []
    with pd.HDFStore(
        str(Path(cfg["paths"]["processed"]) / "data.h5"), mode="r"
    ) as store:
        for key in [k for k in store.keys() if k.endswith("/game")]:
            _, sid, trial, run_dir, _ = key.split("/")
            if sid not in cfg["sub"] or sid in exclude or trial not in trials:
                continue
            game = store[key]
            if game.empty:
                continue
            game = game.assign(
                timestamp=pd.to_numeric(game["timestamp"], errors="coerce")
            )
            actions = run_actions(game)
            bounds = stage_bounds(actions, cfg["alt_reward"]["min_stage_run_s"])
            if bounds is None:
                continue
            starts = [actions["timestamp"].iloc[0], *bounds[:2]]
            stage_of = np.searchsorted(bounds, actions["timestamp"])
            for i, stage in enumerate(STAGES):
                rewards = actions.loc[stage_of == i, "reward"].to_numpy(float)
                rows.append(
                    {
                        "subject": sid,
                        "trial": trial,
                        "run": int(run_dir.replace("run_", "")),
                        "step": i,
                        "label": 0,
                        "stage": stage,
                        "event_timestamp": float(starts[i]),
                        "window": float(bounds[i] - starts[i]),
                        "n_actions": len(rewards),
                        "positive": rewards[rewards > 0].sum(),
                        "penalty": -rewards[rewards < 0].sum(),
                    }
                )
    return pd.DataFrame(rows)


def add_eye_features(cfg: dict, segments: pd.DataFrame) -> pd.DataFrame:
    """segments plus the configured eye features over each whole stage."""

    def compute_window(step_ts, eye_min, step, window, event_ts, label=None):
        lo = (event_ts - eye_min) * 1000.0
        return lo, lo + window * 1000.0, window

    features = build_features_core(cfg, segments, compute_window, aoi=False)
    columns = RUN_KEYS + cfg["stage_anova"]["features"]
    return segments.merge(features[columns], on=RUN_KEYS, how="left")


def stage_cells(
    data: pd.DataFrame, features: list[str], no_llm_trial: str
) -> pd.DataFrame:
    """One row per participant x condition x stage: rewards per action, eye means."""

    def summarize(group: pd.DataFrame) -> pd.Series:
        n, positive, penalty = group[["n_actions", "positive", "penalty"]].sum()
        out = {
            "net_reward_per_action": (positive - penalty) / n,
            "positive_reward_per_action": positive / n,
            "penalty_per_action": penalty / n,
        }
        for feature in features:
            valid = group.dropna(subset=[feature])
            out[feature] = (
                np.average(valid[feature], weights=valid["window"])
                if len(valid)
                else np.nan
            )
        return pd.Series(out)

    condition = np.where(data["trial"] == no_llm_trial, "no_llm", "llm")
    return (
        data.assign(condition=condition)
        .groupby(["subject", "condition", "stage"])
        .apply(summarize, include_groups=False)
        .reset_index()
    )


def rm_anova(x: np.ndarray) -> tuple[float, float]:
    """One-way repeated-measures ANOVA on a participants x levels array.

    Returns:
        F and its Greenhouse-Geisser-corrected p-value.
    """
    n, k = x.shape
    residual = x - x.mean(0) - x.mean(1, keepdims=True) + x.mean()
    df1, df2 = k - 1, (k - 1) * (n - 1)
    f = (n * ((x.mean(0) - x.mean()) ** 2).sum() / df1) / ((residual**2).sum() / df2)
    center = np.eye(k) - 1 / k
    cov = center @ np.cov(x, rowvar=False) @ center
    eps = min(1.0, np.trace(cov) ** 2 / (df1 * np.trace(cov @ cov)))
    return f, stats.f.sf(f, df1 * eps, df2 * eps)


def measure_tests(cells: pd.DataFrame, measure: str) -> list[dict]:
    """All ANOVAs and paired t-tests for one measure; `group` sets the FDR family."""
    wide = cells.pivot_table(
        index="subject", columns=["condition", "stage"], values=measure
    )
    llm, no_llm = wide["llm"][STAGES], wide["no_llm"][STAGES]
    both = pd.concat({"llm": llm, "no_llm": no_llm}, axis=1).dropna()
    anovas = {
        "stage | llm": llm,
        "stage | no_llm": no_llm,
        "stage x condition": both["llm"] - both["no_llm"],
    }
    diffs = {
        "llm - no_llm": (both["llm"].mean(1) - both["no_llm"].mean(1), "condition")
    }
    diffs |= {f"llm - no_llm | {s}": (llm[s] - no_llm[s], s) for s in STAGES}
    for cond, x in [("llm", llm), ("no_llm", no_llm)]:
        diffs |= {
            f"{b} - {a} | {cond}": (x[b] - x[a], "stage pairs") for a, b in STAGE_PAIRS
        }

    rows = []
    for test, x in anovas.items():
        x = x.dropna().to_numpy()
        f, p = rm_anova(x)
        rows.append({"test": test, "group": test, "stat": f, "p": p, "n": len(x)})
    for test, (d, group) in diffs.items():
        d = d.dropna()
        t, p = stats.ttest_1samp(d, 0.0)
        rows.append(
            {
                "test": test,
                "group": group,
                "stat": t,
                "p": p,
                "n": len(d),
                "mean_diff": d.mean(),
            }
        )
    return [{"measure": measure, **row} for row in rows]


def stage_tests(cells: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """measure_tests for every reward and eye measure, with BH-FDR q per family."""
    tests = pd.DataFrame(
        [row for m in REWARDS + features for row in measure_tests(cells, m)]
    )
    family = np.where(tests["measure"].isin(REWARDS), "reward", "eye")
    tests["q"] = np.nan
    for _, idx in tests.groupby([family, tests["group"]]).groups.items():
        p = tests.loc[idx, "p"].dropna()
        tests.loc[p.index, "q"] = multipletests(p, method="fdr_bh")[1]
    return tests


def run(cfg: dict) -> Path:
    """Build stage cells, run the tests, write cells.csv and tests.csv; return the folder."""
    sa = cfg["stage_anova"]
    data = add_eye_features(cfg, stage_segments(cfg))
    cells = stage_cells(data, sa["features"], sa["no_llm_trial"])
    out_dir = Path(cfg["paths"]["processed"]) / sa["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    cells.to_csv(out_dir / "cells.csv", index=False)
    stage_tests(cells, sa["features"]).to_csv(out_dir / "tests.csv", index=False)
    return out_dir
