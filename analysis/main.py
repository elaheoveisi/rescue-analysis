from pathlib import Path

import pandas as pd
import yaml
from features.extract_features import extract_features
from features.gaze_entropy import run_entropy_grouped
from features.victim_aoi import run_object_aoi
from features.vs_mot_kmeans import run_vs_mot_kmeans
from model.glmm import run_all as run_glmmsecond
from classification.classifier import build_features_dataset as build_info_request_features
from classification.classifier import run_models as run_info_request_models
from classification.meanwin import run as run_info_request_meanwin
from classification.pause import run as run_info_request_pause
from classification.stepwin import run as run_info_request_stepwin
from model.alt_only_reward import run as run_alt_only_reward
from model.power_analysis import run as run_power_analysis
from model.slip_predict import run as run_slip_predict
from model.stage_anova import run as run_stage_anova
from model.struggle_eyes import run as run_struggle_eyes
from model.struggle_predict import run as run_struggle_predict
from prepare_data.data import split_all_data_by_trial
from utils import skip_run

# from validate_aoi_fixations import run_validation

with open("configs/analysis.yml") as f:
    cfg = yaml.safe_load(f)


with skip_run("skip", "split_data_by_trial") as check, check():
    split_all_data_by_trial(cfg)

with skip_run("skip", "vs_mot_classification") as check, check():
    run_vs_mot_kmeans(
        Path(cfg["paths"]["raw"]),
        Path(cfg["paths"]["processed"]),
        exclude=cfg["vs_mot"]["exclude"],
        extra=cfg["vs_mot"]["extra"],
    )

with skip_run("skip", "extract_features") as check, check():
    df = extract_features(cfg)
    processed_dir = Path(cfg["paths"]["processed"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    out = processed_dir / "features_all_subjects.csv"
    df.to_csv(out, index=False)
    print(f"\nfeatures -> {out}")

with skip_run("skip", "victim_aoi") as check, check():
    run_object_aoi(cfg)

# with skip_run("skip", "validate_victim_aoi") as check, check():
#     run_validation(cfg)

with skip_run("skip", "gaze_entropy") as check, check():
    run_entropy_grouped(cfg)

with skip_run("skip", "mixed_effect_model") as check, check():
    # Read the df
    df = pd.read_csv("data/processed/features_all_subjects.csv")
    glmm_results = run_glmmsecond(cfg, dataframes={"best_features": df})
    if glmm_results is not None and not glmm_results.empty:
        processed_dir = Path(cfg["paths"]["processed"])
        filename = cfg.get("glmm2", {}).get("output_file", "glmm2_results.csv")
        out = processed_dir / filename
        out.parent.mkdir(parents=True, exist_ok=True)
        glmm_results.to_csv(out, index=False)
        print(f"\nglmmsecond -> {out}")

with skip_run("skip", "power_analysis") as check, check():
    run_power_analysis(cfg)

with skip_run("skip", "general_gaze_features") as check, check():
    build_info_request_features(cfg, general=True)

with skip_run("skip", "info_request_features") as check, check():
    build_info_request_features(cfg)

with skip_run("skip", "info_request_models") as check, check():
    run_info_request_models(cfg)

with skip_run("skip", "info_request_stepwin") as check, check():
    # Pick any of: "all", "expert", "novice" -> leave-one-subject-out within that group
    # "expert_to_novice", "novice_to_expert" -> train on one group, test on the other
    # (reuses the "all" features files)
    run_info_request_stepwin(
        cfg, modes=["all"]
    )

with skip_run("skip", "info_request_pause") as check, check():
    run_info_request_pause(cfg)

with skip_run("skip", "info_request_meanwin") as check, check():
    run_info_request_meanwin(cfg)

with skip_run("run", "alt_only_reward") as check, check():
    # Eye/AOI features vs reward after each Alt press (see model/alt_only_reward.py)
    out = run_alt_only_reward(cfg)
    print(f"\nalt_only_reward -> {out}")

with skip_run("skip", "stage_anova") as check, check():
    # Rewards and eye features across stages, LLM vs no-LLM (see model/stage_anova.py)
    out = run_stage_anova(cfg)
    print(f"\nstage_anova -> {out}")

with skip_run("skip", "struggle_eyes") as check, check():
    # Gaze entropy while struggling vs playing normally (see model/struggle_eyes.py)
    out = run_struggle_eyes(cfg)
    print(f"\nstruggle_eyes -> {out}")

with skip_run("skip", "struggle_predict") as check, check():
    # Predict struggle blocks from eye features (see model/struggle_predict.py)
    out = run_struggle_predict(cfg)
    print(f"\nstruggle_predict -> {out}")

with skip_run("skip", "slip_predict") as check, check():
    # Predict a slip after AI help from eye movements (see model/slip_predict.py)
    out = run_slip_predict(cfg)
    print(f"\nslip_predict -> {out}")
