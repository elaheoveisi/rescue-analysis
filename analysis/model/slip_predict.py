"""Predict a slip after AI help from eye movements.

Moves are counted from the first action after each Alt press (move 0) until
the next AI help (Alt or automatic) or the end of the run. Every check_every
moves (move k = 5, 10, 15, ...) there is one check:
  - timer: k, the number of moves since the help;
  - eyes: the configured eye features over moves k - eye_moves .. k;
  - slip: 1 when the next label_moves moves earn 0 points or less (no rescue,
    or penalties cancel it out), else 0.
A check is skipped when its label moves would reach the next AI help.

Three feature sets (timer only, eyes only, timer + eyes) are each tested with
logistic regression and random forest, leave-one-participant-out.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from classification.features import build_features_core
from features.event_windows import load_run, run_events, window_slice
from features.gaze_entropy import general_entropy_features
from model.alt_only_reward import run_actions
from model.struggle_predict import (
    block_window,
    make_model,
    person_normalize,
    random_forest,
)

KEYS = ["subject", "trial", "run", "step"]
TIMER = "moves_since_help"


def help_checks(
    actions: pd.DataFrame, press: float, next_help: float, sp: dict
) -> list[dict]:
    """Checks after one Alt press: timer, eye-window span (t0, t1) and slip label."""
    after = actions[(actions["timestamp"] > press) & (actions["timestamp"] < next_help)]
    ts, reward = after["timestamp"].to_numpy(), after["reward"].to_numpy()
    rows = []
    for k in range(sp["check_every"], len(ts) - sp["label_moves"], sp["check_every"]):
        if k < sp["eye_moves"]:
            continue
        future = reward[k + 1 : k + 1 + sp["label_moves"]]
        rows.append(
            {
                TIMER: k,
                "t0": ts[k - sp["eye_moves"]],
                "t1": ts[k],
                "slip": int(future.sum() <= 0),
            }
        )
    return rows


def build_checks(cfg: dict) -> pd.DataFrame:
    """Every check of every Alt press in the LLM trials, with general SGE/GTE."""
    sp, ir = cfg["slip_predict"], cfg["info_request"]
    exclude = set(ir["exclude_participants"])
    processed = Path(cfg["paths"]["processed"])
    rows, timelines = [], {}
    with pd.HDFStore(str(processed / "data.h5"), mode="r") as store:
        for key in sorted(k for k in store.keys() if k.endswith("/game")):
            _, sid, trial, run_dir, _ = key.split("/")
            if sid not in cfg["sub"] or sid in exclude or trial not in ir["llm_trials"]:
                continue
            run = int(run_dir.replace("run_", ""))
            loaded = load_run(store, sid, trial, run)
            if loaded is None:
                continue
            game, _, eye_min = loaded
            actions = run_actions(game)
            helps = run_events(store, key, game, ir["auto_interval_steps"], timelines)
            helps = helps.sort_values("timestamp")
            help_ts, labels = helps["timestamp"].to_numpy(), helps["label"].to_numpy()
            fixations = pd.read_csv(
                processed / sid / trial / f"{run_dir}_fixations.csv"
            )
            for i in np.where(labels == 1)[0]:
                next_help = help_ts[i + 1] if i + 1 < len(help_ts) else np.inf
                for check in help_checks(actions, help_ts[i], next_help, sp):
                    lo = (check["t0"] - eye_min) * 1000.0
                    hi = (check["t1"] - eye_min) * 1000.0
                    window = window_slice(fixations, "start_ms", lo, hi)
                    entropy = general_entropy_features(
                        window, sp["entropy"], cfg["eyetracker"]
                    )
                    rows.append(
                        {"subject": sid, "trial": trial, "run": run, **check, **entropy}
                    )
    checks = pd.DataFrame(rows)
    return checks.assign(step=np.arange(len(checks)))


def add_eye_features(cfg: dict, checks: pd.DataFrame) -> pd.DataFrame:
    """Checks with kinematics and AOI features of their eye windows added."""
    events = checks.assign(
        label=0, window=checks["t1"] - checks["t0"], event_timestamp=checks["t0"]
    )
    feature_cfg = {**cfg, "entropy_groups": cfg["slip_predict"]["aoi_groups"]}
    window = build_features_core(feature_cfg, events, block_window, aoi=True)
    new = [c for c in window.columns if c not in checks.columns]
    return checks.merge(window[KEYS + new], on=KEYS)


def loso_scores(
    x: pd.DataFrame, y: np.ndarray, subjects: pd.Series, new_model, threshold: float
) -> dict:
    """AUC, balanced accuracy and median per-participant AUC, leave-one-participant-out."""
    prob = np.zeros(len(y))
    per_person = []
    for subject in subjects.unique():
        test = (subjects == subject).to_numpy()
        prob[test] = new_model().fit(x[~test], y[~test]).predict_proba(x[test])[:, 1]
        if len(set(y[test])) == 2:
            per_person.append(roc_auc_score(y[test], prob[test]))
    return {
        "auc": roc_auc_score(y, prob),
        "balanced_accuracy": balanced_accuracy_score(y, prob >= threshold),
        "median_auc_per_person": float(np.median(per_person)),
    }


def run(cfg: dict) -> Path:
    """Write the checks, model scores and logistic coefficients; return their folder."""
    sp = cfg["slip_predict"]
    checks = add_eye_features(cfg, build_checks(cfg))
    missing = [f for f in sp["features"] if f not in checks.columns]
    if missing:
        raise ValueError(f"slip_predict.features not computed: {missing}")

    eyes = checks[sp["features"]].astype(float)
    if sp["person_normalize"]:
        eyes = person_normalize(eyes, checks["subject"])
    timer = checks[[TIMER]].astype(float)
    feature_sets = {
        "timer": timer,
        "eyes": eyes,
        "timer + eyes": pd.concat([timer, eyes], axis=1),
    }
    models = {
        "logistic": lambda: make_model(sp["c"]),
        "random_forest": lambda: random_forest(sp["random_forest"]),
    }
    y = checks["slip"].to_numpy()
    scores = pd.DataFrame(
        [
            {"features": f, "model": m}
            | loso_scores(x, y, checks["subject"], new_model, sp["threshold"])
            for f, x in feature_sets.items()
            for m, new_model in models.items()
        ]
    ).assign(n_checks=len(y), slip_rate=y.mean())

    x = feature_sets["timer + eyes"]
    logistic = make_model(sp["c"]).fit(x, y)
    coefficients = pd.DataFrame(
        {"feature": x.columns, "coefficient": logistic[-1].coef_[0]}
    ).sort_values("coefficient", key=abs, ascending=False)

    out_dir = Path(cfg["paths"]["processed"]) / sp["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    checks.to_csv(out_dir / "checks.csv", index=False)
    scores.to_csv(out_dir / "scores.csv", index=False)
    coefficients.to_csv(out_dir / "coefficients.csv", index=False)
    return out_dir
