from pathlib import Path

import pandas as pd
import yaml
from classification.classifier import (
    build_features_dataset as build_info_request_features,
)
from classification.classifier import (
    run_classifiers,
)
from classification.meanwin import run as run_info_request_meanwin
from classification.pause import run as run_info_request_pause
from classification.stepwin import run as run_info_request_stepwin
from features import game_steps
from features.extract_features import extract_features
from features.gaze_entropy import run_entropy_grouped
from features.victim_aoi import run_object_aoi
from features.vs_mot_kmeans import run_vs_mot_kmeans
from model import alt_only_reward, slip_predict, stage_anova, struggle_eyes, struggle_predict
from model.glmm import run_all as run_glmmsecond
from model.power_analysis import run as run_power_analysis
from prepare_data.data import split_all_data_by_trial
from utils import processed_dir, save_table, skip_run

with open("configs/analysis.yml") as f:
    cfg = yaml.safe_load(f)

# Stage outputs live in these subfolders of paths.processed; the shared inputs
# (data.h5, <subject>/<trial>/, grids/, object_aoi_*, features_all_subjects.csv)
# stay at the processed root because other modules open them by name.
PROCESSED = processed_dir(cfg)
FEATURES_DIR = processed_dir(cfg, "features")
STATS_DIR = processed_dir(cfg, "stats")
INFO_REQUEST_DIR = processed_dir(cfg, "info_request")


with skip_run("skip", "split_data_by_trial") as check, check():
    split_all_data_by_trial(cfg)

with skip_run("skip", "vs_mot_classification") as check, check():
    clusters = run_vs_mot_kmeans(
        Path(cfg["paths"]["raw"]),
        exclude=cfg["vs_mot"]["exclude"],
        extra=cfg["vs_mot"]["extra"],
    )
    save_table(
        STATS_DIR,
        {
            "vs_mot_subject_clusters.csv": clusters["subject_clusters"],
            "vs_mot_cluster_summary.csv": clusters["summary"],
            "vs_mot_skipped_subjects.csv": clusters["skipped"],
        },
    )

with skip_run("skip", "extract_features") as check, check():
    df = extract_features(cfg)
    save_table(PROCESSED, {"features_all_subjects.csv": df})

with skip_run("skip", "victim_aoi") as check, check():
    feat_df, trans_df, fix_df = run_object_aoi(cfg)
    save_table(
        PROCESSED,
        {
            "object_aoi_features.csv": feat_df,
            "object_aoi_transitions.csv": trans_df,
            "object_aoi_fixations.csv": fix_df,
        },
    )

with skip_run("skip", "gaze_entropy") as check, check():
    ent_df = run_entropy_grouped(cfg)
    save_table(FEATURES_DIR, {"entropy_features_grouped.csv": ent_df})

with skip_run("skip", "mixed_effect_model") as check, check():
    # Read the df
    df = pd.read_csv("data/processed/features_all_subjects.csv")
    glmm_results = run_glmmsecond(cfg, dataframes={"best_features": df})
    if glmm_results is not None and not glmm_results.empty:
        filename = cfg.get("glmm2", {}).get("output_file", "glmm2_results.csv")
        save_table(STATS_DIR, {filename: glmm_results})

with skip_run("skip", "power_analysis") as check, check():
    entropy_df, power_df = run_power_analysis(cfg)
    save_table(
        STATS_DIR,
        {
            "entropy_features_by_condition.csv": entropy_df,
            "power_analysis_summary.csv": power_df,
        },
    )

with skip_run("skip", "general_gaze_features") as check, check():
    events_df, features_df = build_info_request_features(cfg, general=True)
    ir = cfg["info_request"]
    save_table(
        FEATURES_DIR,
        {
            ir.get("general_events_file", "general_gaze_events.csv"): events_df,
            ir.get("general_features_file", "general_gaze_features.csv"): features_df,
        },
    )

with skip_run("skip", "info_request_features") as check, check():
    events_df, features_df = build_info_request_features(cfg)
    ir = cfg["info_request"]
    save_table(
        INFO_REQUEST_DIR,
        {
            ir.get("events_file", "info_request_events.csv"): events_df,
            ir.get("features_file", "info_request_features.csv"): features_df,
        },
    )

with skip_run("skip", "info_request_models") as check, check():
    ir = cfg["info_request"]
    features_df = pd.read_csv(
        INFO_REQUEST_DIR / ir.get("features_file", "info_request_features.csv")
    )
    results, shap_df, cm = run_classifiers(cfg, features_df)
    save_table(
        INFO_REQUEST_DIR,
        {
            ir.get("results_file", "info_request_classifier_results.csv"): results,
            ir.get("confusion_matrix_file", "info_request_confusion_matrix.csv"): cm,
            ir.get("shap_file", "info_request_shap_values.csv"): shap_df,
        },
    )

with skip_run("skip", "info_request_stepwin") as check, check():
    # Pick any of: "all", "expert", "novice" -> leave-one-subject-out within that group
    # "expert_to_novice", "novice_to_expert" -> train on one group, test on the other
    # (reuses the "all" features files)
    for suffix, tables in run_info_request_stepwin(cfg, modes=["all"]):
        save_table(
            INFO_REQUEST_DIR,
            {f"info_request_{name}_{suffix}.csv": df for name, df in tables.items()},
        )

with skip_run("skip", "info_request_pause") as check, check():
    for suffix, tables in run_info_request_pause(cfg):
        save_table(
            INFO_REQUEST_DIR,
            {f"info_request_{name}_{suffix}.csv": df for name, df in tables.items()},
        )

with skip_run("skip", "info_request_meanwin") as check, check():
    for suffix, tables in run_info_request_meanwin(cfg):
        save_table(
            INFO_REQUEST_DIR,
            {f"info_request_{name}_{suffix}.csv": df for name, df in tables.items()},
        )

with skip_run("run", "alt_only_reward") as check, check():
    # Eye/AOI features vs reward after each Alt press (see model/alt_only_reward.py)
    group = cfg["alt_reward"].get("expertise_filter")
    if group not in (None, "expert", "novice"):
        raise ValueError(
            f"alt_reward.expertise_filter must be null, expert or novice, got {group!r}"
        )
    events = alt_only_reward.build_events(cfg)
    features = alt_only_reward.build_features(cfg, events).merge(
        alt_only_reward.build_entropy(cfg, events),
        on=game_steps.EVENT_KEYS,
        how="left",
    )
    table = events.merge(features, on=game_steps.EVENT_KEYS, how="left")
    out_dir = alt_only_reward.output_folder(cfg)
    correlations = alt_only_reward.run_correlations(cfg, table)
    # save_table(out_dir, {"correlations.csv": correlations, "windows.csv": table})

with skip_run("skip", "stage_anova") as check, check():
    # Rewards and eye features across stages, LLM vs no-LLM (see model/stage_anova.py)
    sa = cfg["stage_anova"]
    segments = stage_anova.add_eye_features(cfg, stage_anova.stage_segments(cfg))
    cells = stage_anova.stage_cells(segments, sa["features"], sa["no_llm_trial"])
    tests = stage_anova.stage_tests(cells, sa["features"])
    out_dir = Path(cfg["paths"]["processed"]) / sa["output_dir"]
    save_table(out_dir, {"cells.csv": cells, "tests.csv": tests})

with skip_run("skip", "struggle_eyes") as check, check():
    # Gaze entropy while struggling vs playing normally (see model/struggle_eyes.py)
    block_features = cfg["struggle_eyes"]["features"]
    blocks = struggle_eyes.build_blocks(cfg)
    uncomputed = [f for f in block_features if blocks[f].isna().all()]
    if uncomputed:
        raise ValueError(f"struggle_eyes.features not computed (check names): {uncomputed}")
    out_dir = Path(cfg["paths"]["processed"]) / cfg["struggle_eyes"]["output_dir"]
    results = struggle_eyes.struggle_tests(blocks, block_features)
    shares = struggle_eyes.stage_shares(blocks)
    share_tests = struggle_eyes.stage_tests(shares)
    condition_tests = struggle_eyes.condition_tests(blocks)
    save_table(
        out_dir,
        {
            "blocks.csv": blocks,
            "results.csv": results,
            "stage_shares.csv": shares,
            "stage_tests.csv": share_tests,
            "condition_tests.csv": condition_tests,
        },
    )

with skip_run("skip", "struggle_predict") as check, check():
    # Predict struggle blocks from eye features (see model/struggle_predict.py)
    sp = cfg["struggle_predict"]
    blocks = struggle_predict.add_window_features(cfg, struggle_predict.load_blocks(cfg))
    uncomputed = [f for f in sp["features"] if f not in blocks.columns]
    if uncomputed:
        raise ValueError(f"struggle_predict.features not computed: {uncomputed}")
    x = blocks[sp["features"]].astype(float)
    if sp["person_normalize"]:
        x = struggle_predict.person_normalize(x, blocks["subject"])
    y = (blocks["grp"] == "struggle").to_numpy(dtype=int)
    models = {
        "logistic": lambda: struggle_predict.make_model(sp["c"]),
        "random_forest": lambda: struggle_predict.random_forest(sp["random_forest"]),
    }
    probs = {
        model_name: struggle_predict.loso_probabilities(x, y, blocks["subject"], new_model)
        for model_name, new_model in models.items()
    }
    score_table = pd.DataFrame(
        [
            {
                "model": model_name,
                **struggle_predict.scores(y, prob, blocks["subject"], sp["threshold"]),
            }
            for model_name, prob in probs.items()
        ]
    )
    out_dir = Path(cfg["paths"]["processed"]) / sp["output_dir"]
    predictions = blocks[[*struggle_predict.KEYS, "condition", "stage", "grp"]].assign(
        **{f"prob_{model_name}": prob for model_name, prob in probs.items()}
    )
    coefficients = struggle_predict.coefficients(x, y, sp["c"])
    importances = struggle_predict.importances(x, y, sp["random_forest"])
    save_table(
        out_dir,
        {
            "predictions.csv": predictions,
            "scores.csv": score_table,
            "coefficients.csv": coefficients,
            "importances.csv": importances,
        },
    )

with skip_run("skip", "slip_predict") as check, check():
    # Predict a slip after AI help from eye movements (see model/slip_predict.py)
    sp = cfg["slip_predict"]
    checks = slip_predict.add_eye_features(cfg, slip_predict.build_checks(cfg))
    uncomputed = [f for f in sp["features"] if f not in checks.columns]
    if uncomputed:
        raise ValueError(f"slip_predict.features not computed: {uncomputed}")
    eyes = checks[sp["features"]].astype(float)
    if sp["person_normalize"]:
        eyes = struggle_predict.person_normalize(eyes, checks["subject"])
    timer = checks[[slip_predict.TIMER]].astype(float)
    feature_sets = {
        "timer": timer,
        "eyes": eyes,
        "timer + eyes": pd.concat([timer, eyes], axis=1),
    }
    y = checks["slip"].to_numpy()
    models = {
        "logistic": lambda: struggle_predict.make_model(sp["c"]),
        "random_forest": lambda: struggle_predict.random_forest(sp["random_forest"]),
    }
    slip_scores = pd.DataFrame(
        [
            {
                "features": set_name,
                "model": model_name,
                **slip_predict.loso_scores(x, y, checks["subject"], new_model, sp["threshold"]),
            }
            for set_name, x in feature_sets.items()
            for model_name, new_model in models.items()
        ]
    ).assign(n_checks=len(y), slip_rate=y.mean())
    both = feature_sets["timer + eyes"]
    fitted = struggle_predict.make_model(sp["c"]).fit(both, y)
    coefficients = pd.DataFrame(
        {"feature": both.columns, "coefficient": fitted[-1].coef_[0]}
    ).sort_values("coefficient", key=abs, ascending=False)
    out_dir = Path(cfg["paths"]["processed"]) / sp["output_dir"]
    save_table(
        out_dir,
        {
            "checks.csv": checks,
            "scores.csv": slip_scores,
            "coefficients.csv": coefficients,
        },
    )
