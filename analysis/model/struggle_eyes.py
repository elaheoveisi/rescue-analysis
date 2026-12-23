"""Eye features while participants struggle vs play normally, in blocks of moves.

Every run is cut into consecutive blocks of block_moves[kind] moves (actions):
  - roam:   struggle = no pick-up attempt in the block, normal = at least one;
  - streak: struggle = 2+ penalties (reward < 0) and no rescue, normal = no
            penalty; other blocks are "unclear" (counted, not compared).
Features (struggle_eyes.features: general SGE/GTE and/or kinematics features
such as mean_fixation_dur_ms) cover the block's time span: its first move to
the next block's first move. Each block's stage is the action third of the run
holding its middle move.

Tests (Wilcoxon signed-rank, paired by participant; BH-FDR per family):
  - struggle vs normal: each participant's struggle - normal difference, taken
    within stage and averaged over stages;
  - struggle across stages: % of blocks that are struggle per participant and
    stage; Friedman test over the three stages, then pairwise Wilcoxon tests;
  - struggle AI vs no-AI: % of blocks that are struggle per participant in each
    condition, overall and per stage.
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from features.eye_tracking_features import kinematics
from features.event_windows import load_run, window_slice
from features.gaze_entropy import general_entropy_features
from model.alt_only_reward import STAGES

ENTROPY_FEATURES = {"sge_general", "gte_general"}
PICK_UP = 3  # MiniGrid action code


def action_rows(game: pd.DataFrame) -> pd.DataFrame:
    """One row per action of a run (first frame of each new total_steps value)."""
    frame = game.sort_values("timestamp", kind="stable")
    steps = frame["total_steps"]
    actions = frame[steps > steps.iloc[0]].drop_duplicates("total_steps")
    return actions[["timestamp", "action", "reward"]].reset_index(drop=True)


def block_label(kind: str, block: pd.DataFrame) -> str:
    """struggle, normal or unclear for one block of moves."""
    if kind == "roam":
        return "normal" if (block["action"] == PICK_UP).any() else "struggle"
    penalties, rescues = (block["reward"] < 0).sum(), (block["reward"] > 0).sum()
    if penalties >= 2 and rescues == 0:
        return "struggle"
    return "normal" if penalties == 0 else "unclear"


def run_blocks(actions: pd.DataFrame, block_moves: dict[str, int]) -> pd.DataFrame:
    """Every block of a run: kind, label, stage and time span (t0, t1)."""
    n, ts = len(actions), actions["timestamp"].to_numpy()
    rows = []
    for kind, size in block_moves.items():
        for first in range(0, n - size, size):  # the next move closes the block
            rows.append(
                {
                    "kind": kind,
                    "first_move": first,
                    "grp": block_label(kind, actions.iloc[first : first + size]),
                    "stage": STAGES[min(3 * (first + size // 2) // n, 2)],
                    "t0": ts[first],
                    "t1": ts[first + size],
                }
            )
    columns = ["kind", "first_move", "grp", "stage", "t0", "t1"]
    return pd.DataFrame(rows, columns=columns)


def window_features(
    cfg: dict,
    fix: pd.DataFrame,
    sacc: pd.DataFrame,
    eye: pd.DataFrame,
    lo: float,
    window_s: float,
) -> dict:
    """The configured features of one window (fixations, saccades, eye samples from lo ms)."""
    se = cfg["struggle_eyes"]
    values = general_entropy_features(fix, se["entropy"], cfg["eyetracker"])
    if set(se["features"]) - ENTROPY_FEATURES:
        values |= kinematics(cfg, fix, sacc, eye, lo, window_s)
    return {f: values.get(f, np.nan) for f in se["features"]}


def build_blocks(cfg: dict) -> pd.DataFrame:
    """Every block of every run, with features for the struggle and normal blocks."""
    se = cfg["struggle_eyes"]
    processed = Path(cfg["paths"]["processed"])
    exclude = set(cfg["info_request"]["exclude_participants"])
    all_blocks = []
    with pd.HDFStore(str(processed / "data.h5"), mode="r") as store:
        for key in sorted(k for k in store.keys() if k.endswith("/game")):
            _, sid, trial, run_dir, _ = key.split("/")
            if sid not in cfg["sub"] or sid in exclude or trial not in cfg["trials"]:
                continue
            run = int(run_dir.replace("run_", ""))
            loaded = load_run(store, sid, trial, run)
            if loaded is None:
                continue
            game, eye, eye_min = loaded
            blocks = run_blocks(action_rows(game), se["block_moves"])
            if blocks.empty:
                continue
            run_path = processed / sid / trial / run_dir
            fixations = pd.read_csv(f"{run_path}_fixations.csv")
            saccades = pd.read_csv(f"{run_path}_saccades.csv")
            features = []
            for block in blocks.itertuples():
                if block.grp == "unclear":
                    features.append({})
                    continue
                lo = (block.t0 - eye_min) * 1000.0
                hi = (block.t1 - eye_min) * 1000.0
                features.append(
                    window_features(
                        cfg,
                        window_slice(fixations, "start_ms", lo, hi),
                        window_slice(saccades, "start_ms", lo, hi),
                        window_slice(eye, "rel_ms", lo, hi),
                        lo,
                        block.t1 - block.t0,
                    )
                )
            blocks = pd.concat([blocks, pd.DataFrame(features)], axis=1)
            all_blocks.append(blocks.assign(subject=sid, trial=trial, run=run))
    blocks = pd.concat(all_blocks, ignore_index=True)
    no_ai = blocks["trial"] == se["no_llm_trial"]
    return blocks.assign(condition=np.where(no_ai, "no_ai", "ai"))


def bh(p: pd.Series) -> pd.Series:
    """BH-FDR q-values, NaN where p is NaN."""
    q = pd.Series(np.nan, index=p.index)
    q[p.notna()] = multipletests(p.dropna(), method="fdr_bh")[1]
    return q


def stage_matched_wilcoxon(
    data: pd.DataFrame, feature: str
) -> tuple[float, float, int]:
    """Median and Wilcoxon p of per-participant struggle - normal, matched within stage."""
    cell = (
        data.groupby(["subject", "stage", "grp"])[feature]
        .mean()
        .unstack("grp")
        .dropna()
    )
    diff = (cell["struggle"] - cell["normal"]).groupby("subject").mean()
    return diff.median(), stats.wilcoxon(diff).pvalue, len(diff)


def struggle_tests(blocks: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Struggle vs normal for every kind x condition x feature, with BH-FDR q."""
    compared = blocks[blocks["grp"] != "unclear"]
    rows = []
    for (kind, condition), data in compared.groupby(["kind", "condition"]):
        for feature in features:
            median_diff, p, n = stage_matched_wilcoxon(data, feature)
            by_grp = data.groupby("grp")[feature].mean()
            rows.append(
                {
                    "kind": kind,
                    "condition": condition,
                    "feature": feature,
                    "normal_mean": by_grp["normal"],
                    "struggle_mean": by_grp["struggle"],
                    "median_diff": median_diff,
                    "n_participants": n,
                    "n_struggle_blocks": int((data["grp"] == "struggle").sum()),
                    "p": p,
                }
            )
    result = pd.DataFrame(rows)
    return result.assign(q=bh(result["p"]))


def stage_shares(blocks: pd.DataFrame) -> pd.DataFrame:
    """% of blocks that are struggle, per kind x condition x participant x stage."""
    struggle = blocks.assign(struggle=blocks["grp"] == "struggle")
    keys = ["kind", "condition", "subject", "stage"]
    share = 100 * struggle.groupby(keys)["struggle"].mean()
    return share.rename("pct_struggle").reset_index()


def stage_tests(shares: pd.DataFrame) -> pd.DataFrame:
    """Friedman over the stages and pairwise Wilcoxon, per kind x condition.

    BH-FDR separately over the Friedman tests and over the pairwise tests.
    """
    rows = []
    for (kind, condition), data in shares.groupby(["kind", "condition"]):
        wide = data.pivot(index="subject", columns="stage", values="pct_struggle")
        wide = wide[STAGES].dropna()
        base = {
            "kind": kind,
            "condition": condition,
            "n_participants": len(wide),
            **{f"mean_pct_{s}": wide[s].mean() for s in STAGES},
        }
        p = stats.friedmanchisquare(*(wide[s] for s in STAGES)).pvalue
        rows.append({**base, "test": "friedman", "p": p})
        for a, b in combinations(STAGES, 2):
            p = stats.wilcoxon(wide[a], wide[b]).pvalue
            rows.append({**base, "test": f"{a} vs {b}", "p": p})
    result = pd.DataFrame(rows)
    family = np.where(result["test"] == "friedman", "friedman", "pairwise")
    return result.assign(q=result.groupby(family)["p"].transform(bh))


def condition_tests(blocks: pd.DataFrame) -> pd.DataFrame:
    """% struggle blocks, AI vs no-AI (Wilcoxon), per kind, overall and per stage."""
    blocks = blocks.assign(struggle=blocks["grp"] == "struggle")
    rows = []
    for kind, data in blocks.groupby("kind"):
        for stage in ["all", *STAGES]:
            part = data if stage == "all" else data[data["stage"] == stage]
            pct = 100 * part.groupby(["subject", "condition"])["struggle"].mean()
            wide = pct.unstack("condition").dropna()
            rows.append(
                {
                    "kind": kind,
                    "stage": stage,
                    "mean_pct_ai": wide["ai"].mean(),
                    "mean_pct_no_ai": wide["no_ai"].mean(),
                    "n_participants": len(wide),
                    "p": stats.wilcoxon(wide["ai"], wide["no_ai"]).pvalue,
                }
            )
    result = pd.DataFrame(rows)
    return result.assign(q=bh(result["p"]))


def run(cfg: dict) -> Path:
    """Write blocks and every test table as CSVs; return their folder."""
    features = cfg["struggle_eyes"]["features"]
    blocks = build_blocks(cfg)
    unknown = [f for f in features if blocks[f].isna().all()]
    if unknown:
        raise ValueError(
            f"struggle_eyes.features not computed (check names): {unknown}"
        )
    out_dir = Path(cfg["paths"]["processed"]) / cfg["struggle_eyes"]["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    blocks.to_csv(out_dir / "blocks.csv", index=False)
    struggle_tests(blocks, features).to_csv(out_dir / "results.csv", index=False)
    shares = stage_shares(blocks)
    shares.to_csv(out_dir / "stage_shares.csv", index=False)
    stage_tests(shares).to_csv(out_dir / "stage_tests.csv", index=False)
    condition_tests(blocks).to_csv(out_dir / "condition_tests.csv", index=False)
    return out_dir
