import arviz as az
import pandas as pd
import pymc as pm

from model.glmm import prepare_model_frame

# Prior name -> reported term name: drives both the priors and the az.summary
# rows, so the two lists cannot drift apart.
POPULATION_TERMS = {
    "alpha": "Intercept",
    "beta_condition": "condition_llm",
    "beta_expertise": "expertise_expert",
    "beta_interaction": "condition_llm:expertise_expert",
}
REPORT_COLUMNS = ["outcome", "term", "mean", "sd", "hdi_2.5%", "hdi_97.5%"]
DEFAULT_SAMPLING = {
    "draws": 1000,
    "tune": 1000,
    "chains": 4,
    "target_accept": 0.9,
    "random_seed": 42,
}


def _fixed_effect_rows(idata: az.InferenceData, outcomes: list[str]) -> pd.DataFrame:
    summary = az.summary(idata, var_names=list(POPULATION_TERMS), hdi_prob=0.95)

    rows = []
    for var_name, term_name in POPULATION_TERMS.items():
        for idx, outcome in enumerate(outcomes):
            row_name = f"{var_name}[{idx}]"
            if row_name not in summary.index:
                continue
            stats = summary.loc[row_name]
            rows.append(
                {
                    "outcome": outcome,
                    "term": term_name,
                    "mean": stats["mean"],
                    "sd": stats["sd"],
                    "hdi_2.5%": stats["hdi_2.5%"],
                    "hdi_97.5%": stats["hdi_97.5%"],
                }
            )
    return pd.DataFrame(rows, columns=REPORT_COLUMNS)


def fit_multivariate_mixed_model(
    df: pd.DataFrame,
    outcomes: list[str],
    cfg: dict,
) -> az.InferenceData | None:
    available = [outcome for outcome in outcomes if outcome in df.columns]
    if not available:
        return None

    clean = df.dropna(subset=available).copy()
    clean = clean[
        clean["condition"].isin(["no_llm", "llm"])
        & clean["expertise"].isin(["novice", "expert"])
    ]
    if clean.empty:
        return None

    participant_codes = pd.Categorical(clean["participant"])
    participant_idx = participant_codes.codes
    n_participants = len(participant_codes.categories)

    multivariate_cfg = cfg["glmm2"].get("multivariate", {})
    coding_cfg = multivariate_cfg.get("coding", {})
    condition_true = coding_cfg.get("condition_true", "llm")
    expertise_true = coding_cfg.get("expertise_true", "expert")

    condition_data = (
        clean["condition"].astype(str).eq(condition_true).astype(float).to_numpy()
    )
    expertise_data = (
        clean["expertise"].astype(str).eq(expertise_true).astype(float).to_numpy()
    )
    interaction_data = condition_data * expertise_data
    y = clean[available].astype(float).to_numpy()
    _, n_outcomes = y.shape

    with pm.Model():
        alpha, beta_condition, beta_expertise, beta_interaction = (
            pm.Normal(name, mu=0, sigma=2, shape=n_outcomes)
            for name in POPULATION_TERMS
        )

        sigma_participant = pm.HalfNormal(
            "sigma_participant", sigma=1, shape=n_outcomes
        )
        participant_offset = pm.Normal(
            "participant_offset",
            mu=0,
            sigma=sigma_participant,
            shape=(n_participants, n_outcomes),
        )

        mu = (
            alpha
            + beta_condition * condition_data[:, None]
            + beta_expertise * expertise_data[:, None]
            + beta_interaction * interaction_data[:, None]
            + participant_offset[participant_idx]
        )
        sigma = pm.HalfNormal("sigma", sigma=1, shape=n_outcomes)
        pm.Normal("y_obs", mu=mu, sigma=sigma, observed=y)

        idata = pm.sample(
            **{k: multivariate_cfg.get(k, v) for k, v in DEFAULT_SAMPLING.items()},
            progressbar=False,
        )

    return idata


def run_all(cfg: dict, dataframes: dict) -> pd.DataFrame:
    """Run one multivariate mixed model per dataset."""
    outcomes = cfg["glmm2"]["continuous"] + cfg["glmm2"]["count"]
    rows = []

    for name, df in dataframes.items():
        prepared = prepare_model_frame(df, cfg, outcomes)
        if prepared.empty:
            continue

        modeled = [o for o in outcomes if o in prepared.columns]
        idata = fit_multivariate_mixed_model(prepared, modeled, cfg)
        if idata is None:
            continue

        summary = _fixed_effect_rows(idata, modeled)
        if summary.empty:
            continue

        summary.insert(0, "dataset", name)
        rows.append(summary)

    if not rows:
        return pd.DataFrame(columns=["dataset", *REPORT_COLUMNS])

    return pd.concat(rows, ignore_index=True)
