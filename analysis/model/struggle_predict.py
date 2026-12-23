"""Predict struggle blocks (e.g. roaming) from eye and gaze-location features.

Uses the move blocks written by model/struggle_eyes.py (run it first): its
blocks.csv gives each block's time span, label and general SGE/GTE. Kinematics
and AOI features (share of time on victims, doors, keys, panels, ...) are added
for the same spans. A balanced logistic regression and a balanced random forest
are each tested leave-one-participant-out. With person_normalize, each feature
is z-scored within each participant over all of that participant's blocks
(labels are not used, so the held-out participant's own blocks may set their
scale).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from classification.features import build_features_core

KEYS = ["subject", "trial", "run", "step"]


def block_window(step_ts, eye_min, step, w, event_ts, label=None):
    """Feature window of a block: from its first move (event_ts) for w seconds."""
    lo = (event_ts - eye_min) * 1000.0
    return lo, lo + w * 1000.0, w


def load_blocks(cfg: dict) -> pd.DataFrame:
    """Struggle and normal blocks of the configured kind from struggle_eyes."""
    path = (
        Path(cfg["paths"]["processed"])
        / cfg["struggle_eyes"]["output_dir"]
        / "blocks.csv"
    )
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}; run struggle_eyes first.")
    blocks = pd.read_csv(path)
    kind = cfg["struggle_predict"]["kind"]
    blocks = blocks[(blocks["kind"] == kind) & (blocks["grp"] != "unclear")]
    return blocks.reset_index(drop=True).assign(step=lambda b: b.index)


def add_window_features(cfg: dict, blocks: pd.DataFrame) -> pd.DataFrame:
    """Blocks with kinematics and AOI features of their time spans added."""
    sp = cfg["struggle_predict"]
    events = blocks.assign(
        label=0, window=blocks["t1"] - blocks["t0"], event_timestamp=blocks["t0"]
    )
    feature_cfg = {**cfg, "entropy_groups": sp["aoi_groups"]}
    window = build_features_core(feature_cfg, events, block_window, aoi=True)
    new = [c for c in window.columns if c not in blocks.columns]
    return blocks.merge(window[KEYS + new], on=KEYS)


def person_normalize(features: pd.DataFrame, subjects: pd.Series) -> pd.DataFrame:
    """Z-score every feature within each participant (constant -> NaN)."""
    by_person = features.groupby(subjects)
    spread = by_person.transform("std").replace(0, np.nan)
    return (features - by_person.transform("mean")) / spread


def make_model(c: float) -> Pipeline:
    """Median imputation, scaling, class-balanced L2 logistic regression."""
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=c, class_weight="balanced", max_iter=2000),
    )


def random_forest(rf: dict) -> Pipeline:
    """Median imputation and a class-balanced random forest (rf: forest settings)."""
    return make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            class_weight="balanced", random_state=0, n_jobs=-1, **rf
        ),
    )


def loso_probabilities(
    x: pd.DataFrame, y: np.ndarray, subjects: pd.Series, new_model
) -> np.ndarray:
    """Probability of every row from a model not trained on its participant.

    Args:
        x: Features, one row per block.
        y: 0/1 labels.
        subjects: Participant of each row.
        new_model: Function returning a fresh, unfitted model.
    """
    prob = np.zeros(len(y))
    for subject in subjects.unique():
        test = (subjects == subject).to_numpy()
        model = new_model().fit(x[~test], y[~test])
        prob[test] = model.predict_proba(x[test])[:, 1]
    return prob


def scores(
    y: np.ndarray, prob: np.ndarray, subjects: pd.Series, threshold: float
) -> dict:
    """Balanced accuracy, AUC, median per-participant AUC and class sizes.

    The per-participant AUC skips participants who have only one class.
    """
    per_person = []
    for subject in subjects.unique():
        test = (subjects == subject).to_numpy()
        if len(set(y[test])) == 2:
            per_person.append(roc_auc_score(y[test], prob[test]))
    return {
        "balanced_accuracy": balanced_accuracy_score(y, prob >= threshold),
        "auc": roc_auc_score(y, prob),
        "median_auc_per_person": float(np.median(per_person)),
        "n_struggle": int(y.sum()),
        "n_normal": int((y == 0).sum()),
    }


def coefficients(x: pd.DataFrame, y: np.ndarray, c: float) -> pd.DataFrame:
    """Coefficients of the model fit on all blocks (per SD; + = more struggle)."""
    model = make_model(c).fit(x, y)
    coef = model.named_steps["logisticregression"].coef_[0]
    table = pd.DataFrame({"feature": x.columns, "coefficient": coef})
    return table.sort_values("coefficient", key=abs, ascending=False)


def importances(x: pd.DataFrame, y: np.ndarray, rf: dict) -> pd.DataFrame:
    """Impurity importances of the random forest fit on all blocks (sum to 1)."""
    forest = random_forest(rf).fit(x, y)[-1]
    table = pd.DataFrame(
        {"feature": x.columns, "importance": forest.feature_importances_}
    )
    return table.sort_values("importance", ascending=False)


def run(cfg: dict) -> Path:
    """Write predictions, scores, coefficients and importances; return their folder."""
    sp = cfg["struggle_predict"]
    blocks = add_window_features(cfg, load_blocks(cfg))
    missing = [f for f in sp["features"] if f not in blocks.columns]
    if missing:
        raise ValueError(f"struggle_predict.features not computed: {missing}")
    x = blocks[sp["features"]].astype(float)
    if sp["person_normalize"]:
        x = person_normalize(x, blocks["subject"])
    y = (blocks["grp"] == "struggle").to_numpy(dtype=int)
    models = {
        "logistic": lambda: make_model(sp["c"]),
        "random_forest": lambda: random_forest(sp["random_forest"]),
    }
    probs = {
        name: loso_probabilities(x, y, blocks["subject"], new_model)
        for name, new_model in models.items()
    }
    score_table = pd.DataFrame(
        [
            {"model": name, **scores(y, prob, blocks["subject"], sp["threshold"])}
            for name, prob in probs.items()
        ]
    )

    out_dir = Path(cfg["paths"]["processed"]) / sp["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions = blocks[KEYS + ["condition", "stage", "grp"]].assign(
        **{f"prob_{name}": prob for name, prob in probs.items()}
    )
    predictions.to_csv(out_dir / "predictions.csv", index=False)
    score_table.to_csv(out_dir / "scores.csv", index=False)
    coefficients(x, y, sp["c"]).to_csv(out_dir / "coefficients.csv", index=False)
    importances(x, y, sp["random_forest"]).to_csv(
        out_dir / "importances.csv", index=False
    )
    return out_dir
