"""Eye and AOI features vs reward after each Alt press (within-participant correlations).

For every Alt press in the LLM trials, the windows in cfg["alt_reward"]["windows"]
start at the first action after the press (t0). Eye and AOI features come from
classification.features.build_features_core (the classifier's feature code), so
the feature list is cfg["info_request"]["features"], plus SGE/GTE over the AOI
groups (cfg["alt_reward"]["entropy_features"]), plus the configured AOI features. Rewards are summed over the actions after t0 in each window. Each
feature is correlated with each reward measure within participants (participant x
condition means removed; Pearson and Spearman), for all requests and per stage,
with participant-clustered p-values and BH-FDR per method. With
cfg["alt_reward"]["next_window"], features are also correlated with the reward
of the following window of the same length (reward_timing "next").
"""

from __future__ import annotations

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

from classification.features import build_features_core
from features.event_windows import load_run, run_events
from features.gaze_entropy import build_transition_matrix, regroup_obj_type
from features.gaze_entropy import gte as compute_gte
from features.gaze_entropy import sge as compute_sge
from features.game_steps import EVENT_KEYS, window_slice

OUTCOMES = [
    "positive_reward",
    "penalty_magnitude",
    "net_reward",
    "net_reward_per_action",
]

STAGES = [
    "early",
    "middle",
    "late",
]


def run_actions(game: pd.DataFrame) -> pd.DataFrame:
    """One row per action of one run: the first frame of each new total_steps value.

    The game repeats an action's reward on every frame until the next action, and
    total_steps carries over from the previous run, so the run's starting value is
    not an action of this run.
    """
    frame = game.sort_values("timestamp", kind="stable")
    steps = pd.to_numeric(frame["total_steps"])
    frame = frame.assign(step=steps, reward=pd.to_numeric(frame["reward"]))
    return frame.loc[
        steps > steps.iloc[0], ["step", "timestamp", "reward"]
    ].drop_duplicates("step")


def reward_measures(rewards: np.ndarray) -> dict:
    """Positive reward, penalty magnitude, net reward and net reward per action."""
    positive = float(rewards[rewards > 0].sum())
    penalty = float(-rewards[rewards < 0].sum())
    net = positive - penalty
    return {
        "positive_reward": positive,
        "penalty_magnitude": penalty,
        "net_reward": net,
        "net_reward_per_action": net / len(rewards) if len(rewards) else np.nan,
    }


def window_rewards(actions: pd.DataFrame, lo: float, hi: float) -> dict:
    """n_actions and reward measures of the actions with lo < timestamp <= hi."""
    ts = actions["timestamp"]
    in_window = actions.loc[(ts > lo) & (ts <= hi), "reward"]
    return {
        "n_actions": len(in_window),
        **reward_measures(in_window.to_numpy(dtype=float)),
    }


def next_window_rewards(
    actions: pd.DataFrame,
    t0: float,
    lo: float,
    hi: float,
    data_end: float,
    other_alts: np.ndarray,
) -> dict:
    """Rewards of the following window (t0 + lo, t0 + hi], columns prefixed next_.

    All NaN when that window runs past the episode or the eye data, or when
    another Alt press falls in (t0, t0 + hi]: the reward would then partly follow
    a different request.
    """
    other_alt_inside = ((other_alts > t0) & (other_alts <= t0 + hi)).any()
    if t0 + hi > data_end or other_alt_inside:
        values = dict.fromkeys(["n_actions", *OUTCOMES], np.nan)
    else:
        values = window_rewards(actions, t0 + lo, t0 + hi)
    return {f"next_{key}": value for key, value in values.items()}


def stage_bounds(actions: pd.DataFrame, min_run_s: float = 0.0) -> list[float] | None:
    """Timestamps of the last action of each third of the episode's actions.

    Returns None (run not staged) when the run has fewer than 3 actions or lasts
    less than min_run_s from its first to its last action: in such short runs a
    stage is barely longer than the window being assigned to it.
    """
    ts = actions["timestamp"].to_numpy()
    if len(ts) < 3 or ts[-1] - ts[0] < min_run_s:
        return None
    return [float(third[-1]) for third in np.array_split(ts, 3)]


def assign_stage(t0: float, bounds: list[float] | None, window_s: float) -> str | None:
    """Stage holding the largest part of [t0, t0 + window_s].

    A window that crosses a stage boundary goes to the stage it overlaps most; an
    exact tie goes to the earlier stage. Returns None when there are no bounds or
    the window starts after the episode's last action.
    """
    if bounds is None:
        return None
    starts = [-np.inf, *bounds[:2]]
    overlaps = [
        max(0.0, min(end, t0 + window_s) - max(start, t0))
        for start, end in zip(starts, bounds)
    ]
    best = int(np.argmax(overlaps))
    return STAGES[best] if overlaps[best] > 0 else None


def build_events(cfg: dict) -> pd.DataFrame:
    """One row per Alt press x window: event_timestamp = t0, plus stage and rewards.

    A press is dropped when no action follows it in the episode, when it shares its
    first action with an earlier press, or when another Alt press falls within
    exclude_other_alt_s after t0. A window is dropped when it runs past the episode
    or the eye data. With alt_reward.next_window, next_* columns hold the rewards
    of the following window of the same length (see next_window_rewards).

    Participants come only from cfg["expertise"]: a participant commented out
    there is left out. With alt_reward.expertise_filter set, only that group
    (expert or novice) is kept.
    """
    ar, ir = cfg["alt_reward"], cfg["info_request"]
    group = ar.get("expertise_filter")
    expertise = cfg["expertise"]
    processed = Path(cfg["paths"]["processed"])
    rows, timelines = [], {}
    with pd.HDFStore(str(processed / "data.h5"), mode="r") as store:
        for gk in [k for k in store.keys() if k.endswith("/game")]:
            _, sid, trial, run_dir, _ = gk.split("/")
            if sid not in expertise or trial not in ir["llm_trials"]:
                continue
            if group and expertise[sid] != group:
                continue
            run = int(run_dir.replace("run_", ""))
            loaded = load_run(store, sid, trial, run)
            if loaded is None:
                continue
            game, eye, _ = loaded
            presses = run_events(store, gk, game, ir["auto_interval_steps"], timelines)
            trial_alts = (
                timelines[(sid, trial)].query("label == 1")["timestamp"].to_numpy()
            )
            actions = run_actions(game)
            bounds = stage_bounds(actions, ar["min_stage_run_s"])
            data_end = min(game["timestamp"].max(), eye["timestamp"].max())
            used_t0 = set()
            for press in presses.query("label == 1")["timestamp"]:
                later = actions[actions["timestamp"] > press]
                if later.empty or later["timestamp"].iloc[0] in used_t0:
                    continue
                t0 = float(later["timestamp"].iloc[0])
                used_t0.add(t0)
                if (
                    (trial_alts > t0) & (trial_alts <= t0 + ar["exclude_other_alt_s"])
                ).any():
                    continue
                stage = assign_stage(t0, bounds, ar["stage_window_s"])
                for window, (start, end) in ar["windows"].items():
                    if t0 + end > data_end:
                        continue
                    row = {
                        "subject": sid,
                        "trial": trial,
                        "run": run,
                        "step": int(later["step"].iloc[0]),
                        "label": 1,
                        "window": window,
                        "event_timestamp": t0,
                        "stage": stage,
                        **window_rewards(actions, t0 + start, t0 + end),
                    }
                    if ar["next_window"]:
                        row |= next_window_rewards(
                            actions,
                            t0,
                            end,
                            end + (end - start),
                            data_end,
                            trial_alts,
                        )
                    rows.append(row)
    return pd.DataFrame(rows)


def window_bounds_ms(
    windows: dict, window: str, event_ts: float, eye_min: float
) -> tuple[float, float]:
    """[lo, hi) of one event window in ms since eye-tracking start."""
    start, end = windows[window]
    lo = (event_ts - eye_min + start) * 1000.0
    return lo, lo + (end - start) * 1000.0


def build_features(cfg: dict, events: pd.DataFrame) -> pd.DataFrame:
    """Eye and AOI features of every event window (classifier feature code)."""
    windows = cfg["alt_reward"]["windows"]

    def compute_window(step_ts, eye_min, step, window, event_ts, label=None):
        start, end = windows[window]
        lo, hi = window_bounds_ms(windows, window, event_ts, eye_min)
        return lo, hi, end - start

    aoi_cfg = {**cfg, "entropy_groups": cfg["alt_reward"]["aoi_groups"]}
    return build_features_core(aoi_cfg, events, compute_window, aoi=True)


def window_entropy(
    fixations: pd.DataFrame,
    group_names: list[str],
    min_fixations: int,
) -> dict:
    """SGE and GTE of one window's fixations over the AOI groups.

    Same method as the classifier (classification.features.build_events_core):
    only fixations on a configured group count ("other" and "offscreen" are
    dropped), and both values are NaN with fewer than min_fixations of them.

    Args:
        fixations: The window's fixations, in time order, with obj_type already
            mapped to group names and a duration_ms column.
        group_names: The AOI group names.
        min_fixations: Minimum group fixations needed to compute entropy.

    Returns:
        {"sge": float, "gte": float}, NaN where not computable.
    """
    on_groups = fixations[fixations["obj_type"].isin(group_names)]
    if len(on_groups) < min_fixations:
        return {"sge": np.nan, "gte": np.nan}
    sge = compute_sge(on_groups)
    gte = compute_gte(build_transition_matrix(on_groups, group_names))
    return {
        "sge": np.nan if sge is None else sge,
        "gte": np.nan if gte is None else gte,
    }


def build_entropy(cfg: dict, events: pd.DataFrame) -> pd.DataFrame:
    """SGE and GTE of every event window, over alt_reward.aoi_groups.

    The eye-clock origin of each run is taken from the fixation file's
    eye_origin_timestamp; build_features_core checks that same file against
    the H5 eye data for these runs, so the two clocks agree.
    """
    ar = cfg["alt_reward"]
    groups = ar["aoi_groups"]
    group_names = list(groups)
    min_fixations = cfg["info_request"]["min_fixations"]
    fixations = pd.read_csv(
        Path(cfg["paths"]["processed"]) / "object_aoi_fixations.csv"
    )
    fixations["obj_type"] = fixations["obj_type"].apply(
        lambda t: regroup_obj_type(t, groups)
    )
    by_run = {
        key: run_fix.sort_values("start_ms")
        for key, run_fix in fixations.groupby(["subject", "trial", "run"])
    }

    rows = []
    for ev in events[EVENT_KEYS].itertuples(index=False):
        run_fix = by_run.get((ev.subject, ev.trial, ev.run))
        if run_fix is None:
            continue
        eye_min = float(run_fix["eye_origin_timestamp"].iloc[0])
        lo, hi = window_bounds_ms(ar["windows"], ev.window, ev.event_timestamp, eye_min)
        window_fix = window_slice(run_fix, "start_ms", lo, hi)
        rows.append(
            {
                **ev._asdict(),
                **window_entropy(window_fix, group_names, min_fixations),
            }
        )
    return pd.DataFrame(rows, columns=[*EVENT_KEYS, "sge", "gte"])


def feature_names(cfg: dict) -> list[str]:
    """info_request.features, alt_reward.entropy_features, then AOI features.

    A feature listed in both info_request.features and entropy_features is kept
    once, so it is not tested (and FDR-counted) twice.
    """
    ar = cfg["alt_reward"]
    aoi = [
        f"{g.lower()}_{kind}" for g in ar["aoi_groups"] for kind in ar["aoi_features"]
    ]
    names = cfg["info_request"]["features"] + ar.get("entropy_features", []) + aoi
    return list(dict.fromkeys(names))


def within_correlation(
    data: pd.DataFrame,
    feature: str,
    outcome: str,
    method: str = "pearson",
    min_varying: int = 10,
) -> dict:
    """Within-participant correlation: participant x condition means removed.

    spearman first replaces values by percentile ranks within each group. The
    p-value comes from OLS of the centered outcome on the centered feature with
    participant-clustered SE and a t reference with (participants - 1) df. Not
    tested when fewer than `min_varying` participants vary on the feature.
    """
    groups = ["subject", "trial"]
    data = data.dropna(subset=[feature, outcome])
    data = data[data.groupby(groups)[feature].transform("size") >= 2]
    values = data[[feature, outcome]]
    if method == "spearman":
        values = (values.groupby([data[g] for g in groups]).rank() - 0.5).div(
            data.groupby(groups)[feature].transform("size"), axis=0
        )
    centered = values - values.groupby([data[g] for g in groups]).transform("mean")
    x, y = centered[feature].to_numpy(), centered[outcome].to_numpy()
    n_participants = data["subject"].nunique()
    n_varying = int(
        (centered[feature].abs() > 1e-12).groupby(data["subject"]).any().sum()
    )
    result = {
        "r": np.nan,
        "p": np.nan,
        "n": len(data),
        "n_participants": n_participants,
        "n_participants_varying": n_varying,
    }
    if n_varying < min_varying or x.std() == 0 or y.std() == 0:
        return result
    result["r"] = float(np.corrcoef(x, y)[0, 1])
    fit = sm.OLS(y, x).fit(
        cov_type="cluster", cov_kwds={"groups": data["subject"].to_numpy()}
    )
    if fit.bse[0] > 0:
        result["p"] = float(
            2 * stats.t.sf(abs(fit.params[0] / fit.bse[0]), n_participants - 1)
        )
    return result


def run_correlations(cfg: dict, table: pd.DataFrame) -> pd.DataFrame:
    """Every timing x feature x outcome x condition x stage x window x method.

    reward_timing "same" correlates a window's features with the reward of that
    window; "next" (when alt_reward.next_window is on) with the reward of the
    following window of the same length. BH-FDR is applied per method and per
    reward_timing, so adding "next" leaves the "same" q-values unchanged.
    """
    ar, llm_trials = cfg["alt_reward"], cfg["info_request"]["llm_trials"]
    conditions = {**{t: [t] for t in llm_trials}, "both": llm_trials}
    timings = {"same": "", **({"next": "next_"} if ar["next_window"] else {})}
    cells = product(
        timings.items(),
        feature_names(cfg),
        OUTCOMES,
        conditions.items(),
        ["all", *STAGES],
        ar["windows"],
    )

    rows = []
    for (timing, prefix), feature, outcome, (cond, trials), stage, window in cells:
        cell = table[table["trial"].isin(trials) & (table["window"] == window)]
        if stage != "all":
            cell = cell[cell["stage"] == stage]
        for method in ar["methods"]:
            rows.append(
                {
                    "method": method,
                    "reward_timing": timing,
                    "feature": feature,
                    "outcome": outcome,
                    "condition": cond,
                    "stage": stage,
                    "window": window,
                    **within_correlation(
                        cell,
                        feature,
                        prefix + outcome,
                        method,
                        ar["min_varying_participants"],
                    ),
                }
            )

    result = pd.DataFrame(rows)
    result["q"] = np.nan
    for _, idx in result.groupby(["method", "reward_timing"]).groups.items():
        p = result.loc[idx, "p"].dropna()
        result.loc[p.index, "q"] = multipletests(p, method="fdr_bh")[1]
    return result


def output_folder(cfg: dict) -> Path:
    """paths.processed / alt_reward.output_dir, suffixed _expert or _novice.

    The suffix follows alt_reward.expertise_filter, so a single-group run never
    overwrites the all-participant results.
    """
    ar = cfg["alt_reward"]
    group = ar.get("expertise_filter")
    name = f"{ar['output_dir']}_{group}" if group else ar["output_dir"]
    return Path(cfg["paths"]["processed"]) / name


def run(cfg: dict) -> Path:
    """Build event windows and features, run all correlations, and write the CSVs.

    Returns:
        The folder holding windows.csv and correlations.csv.
    """
    group = cfg["alt_reward"].get("expertise_filter")
    if group not in (None, "expert", "novice"):
        raise ValueError(
            f"alt_reward.expertise_filter must be null, expert or novice, got {group!r}"
        )
    events = build_events(cfg)
    features = build_features(cfg, events).merge(
        build_entropy(cfg, events), on=EVENT_KEYS, how="left"
    )
    table = events.merge(features, on=EVENT_KEYS, how="left")
    out_dir = output_folder(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "windows.csv", index=False)
    run_correlations(cfg, table).to_csv(out_dir / "correlations.csv", index=False)
    return out_dir
