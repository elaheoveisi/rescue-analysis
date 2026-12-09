from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Core metrics
# ---------------------------------------------------------------------------


def sge(labeled: pd.DataFrame) -> float | None:
    """Stationary Gaze Entropy over obj_type, excluding offscreen fixations."""
    on = labeled[labeled["obj_type"] != "offscreen"]["obj_type"]
    if on.empty:
        return None
    p = on.value_counts(normalize=True).values
    return float(-np.sum(p * np.log2(p + 1e-12)))


def dte(labeled: pd.DataFrame) -> float | None:
    """Dwell-Time Entropy over obj_type: same formula as SGE, but weighted by
    summed fixation duration instead of fixation count. Excludes offscreen."""
    on = labeled[labeled["obj_type"] != "offscreen"]
    if on.empty:
        return None
    dur_by_type = on.groupby("obj_type")["duration_ms"].sum()
    total = dur_by_type.sum()
    if total <= 0:
        return None
    p = (dur_by_type / total).values
    return float(-np.sum(p * np.log2(p + 1e-12)))


def gte(matrix: pd.DataFrame) -> float | None:
    """Gaze Transition Entropy from a raw-count transition matrix."""
    counts = matrix.values.astype(float)
    row_totals = counts.sum(axis=1, keepdims=True)
    if row_totals.sum() == 0:
        return None
    with np.errstate(divide="ignore", invalid="ignore"):
        p_cond = np.where(row_totals > 0, counts / row_totals, 0.0)
        h_cond = -np.sum(p_cond * np.log2(p_cond + 1e-12), axis=1)
    p_i = row_totals.flatten() / row_totals.sum()
    return float(np.sum(p_i * h_cond))
    """https://www.tandfonline.com/doi/epdf/10.1080/13658816.2024.2348747?needAccess=true 
      n that study, participants had to choose a hospital under uncertainty
        and time pressure. They reported strategies such as preferring straighter
          roads versus denser road networks. The researchers then used GTE to 
          test whether those different decision strategies were visible in their
            eye movements. 
      They found significant differences in GTE between the strategy groups  """


def build_transition_matrix(labeled: pd.DataFrame, types: list) -> pd.DataFrame:
    """Build a transition count matrix over obj_type for the given type labels."""
    matrix = pd.DataFrame(0, index=types, columns=types)
    seq = [t for t in labeled["obj_type"].tolist() if t in types]
    for src, dst in zip(seq[:-1], seq[1:]):
        matrix.loc[src, dst] += 1
    return matrix


# ---------------------------------------------------------------------------
# AOI-free ("general") entropy: same SGE/GTE, over a fixed screen grid
# ---------------------------------------------------------------------------

OFFSCREEN = "offscreen"


def grid_cell_labels(
    fix: pd.DataFrame, screen_w: int, screen_h: int, grid: tuple[int, int]
) -> pd.Series:
    """Label each fixation with its screen-grid cell, e.g. "r1_c3".

    Args:
        fix: Fixations with pixel columns `x` and `y`.
        screen_w: Screen width in pixels.
        screen_h: Screen height in pixels.
        grid: (rows, cols) of the grid.

    Returns:
        String labels aligned with `fix`; fixations outside the screen (or
        with missing x/y) are labeled "offscreen".

    Raises:
        ValueError: If the grid or screen size is not positive.
    """
    rows, cols = grid
    if rows <= 0 or cols <= 0 or screen_w <= 0 or screen_h <= 0:
        raise ValueError("grid and screen size must be positive")
    x = fix["x"].to_numpy(dtype=float)
    y = fix["y"].to_numpy(dtype=float)
    on = (
        np.isfinite(x) & np.isfinite(y)
        & (x >= 0) & (x < screen_w) & (y >= 0) & (y < screen_h)
    )
    row = np.floor(np.nan_to_num(y) / screen_h * rows).astype(int)
    col = np.floor(np.nan_to_num(x) / screen_w * cols).astype(int)
    labels = [f"r{r}_c{c}" if ok else OFFSCREEN for r, c, ok in zip(row, col, on)]
    return pd.Series(labels, index=fix.index, dtype=object)


def grid_cells(grid: tuple[int, int]) -> list[str]:
    """Every cell label of a (rows, cols) grid, in row-major order."""
    return [f"r{r}_c{c}" for r in range(grid[0]) for c in range(grid[1])]


def grid_labeled_fixations(
    fix_window: pd.DataFrame, screen_w: int, screen_h: int, grid: tuple[int, int]
) -> pd.DataFrame:
    """On-screen fixations in time order, with obj_type set to their grid cell."""
    ordered = fix_window.sort_values("start_ms")
    labeled = ordered[["start_ms", "duration_ms"]].copy()
    labeled["obj_type"] = grid_cell_labels(ordered, screen_w, screen_h, grid)
    return labeled[labeled["obj_type"] != OFFSCREEN]


def scale_entropy(value: float | None, grid: tuple[int, int], normalized: bool) -> float:
    """None -> NaN; clip the -1e-12 from the log2 epsilon; optionally divide by
    log2(number of cells) so values are 0-1 and comparable across grid sizes."""
    if value is None:
        return np.nan
    value = max(value, 0.0)
    return value / np.log2(grid[0] * grid[1]) if normalized else value


def sge_general(
    fix_window: pd.DataFrame,
    screen_w: int,
    screen_h: int,
    grid: tuple[int, int] = (4, 4),
    min_fixations: int = 2,
    normalized: bool = False,
) -> float:
    """Stationary gaze entropy over screen-grid cells instead of AOIs.

    Args:
        fix_window: Fixations of one time window (`start_ms`, `duration_ms`, `x`, `y`).
        screen_w: Screen width in pixels.
        screen_h: Screen height in pixels.
        grid: (rows, cols) of the grid.
        min_fixations: Fewer on-screen fixations than this gives NaN.
        normalized: Divide by log2(rows * cols).

    Returns:
        Entropy in bits (or 0-1 if normalized), NaN if too few fixations.
    """
    labeled = grid_labeled_fixations(fix_window, screen_w, screen_h, grid)
    if len(labeled) < min_fixations:
        return np.nan
    return scale_entropy(sge(labeled), grid, normalized)


def gte_general(
    fix_window: pd.DataFrame,
    screen_w: int,
    screen_h: int,
    grid: tuple[int, int] = (4, 4),
    min_fixations: int = 2,
    normalized: bool = False,
) -> float:
    """Gaze transition entropy over screen-grid cells instead of AOIs.

    Offscreen fixations are dropped before transitions are counted, so a
    transition joins the on-screen fixations on either side of them.
    Arguments and return value as in `sge_general`.
    """
    labeled = grid_labeled_fixations(fix_window, screen_w, screen_h, grid)
    if len(labeled) < min_fixations:
        return np.nan
    return scale_entropy(gte(build_transition_matrix(labeled, grid_cells(grid))), grid, normalized)


def general_entropy_features(
    fix_window: pd.DataFrame, entropy_cfg: dict, eye_cfg: dict
) -> dict[str, float]:
    """sge_general and gte_general with settings from the config.

    Args:
        fix_window: Fixations of one time window.
        entropy_cfg: The `general_entropy` config block (grid, min_fixations, normalized).
        eye_cfg: The `eyetracker` config block (screen_w, screen_h).

    Returns:
        {"sge_general": ..., "gte_general": ...}.
    """
    settings = {
        "screen_w": eye_cfg["screen_w"],
        "screen_h": eye_cfg["screen_h"],
        "grid": tuple(entropy_cfg.get("grid", (4, 4))),
        "min_fixations": entropy_cfg.get("min_fixations", 2),
        "normalized": entropy_cfg.get("normalized", False),
    }
    return {
        "sge_general": sge_general(fix_window, **settings),
        "gte_general": gte_general(fix_window, **settings),
    }


# ---------------------------------------------------------------------------
# Config-driven AOI grouping (same category set used for both SGE and GTE)
# ---------------------------------------------------------------------------

def regroup_obj_type(obj_type: str, groups: dict[str, list[str]]) -> str:
    """Map a raw obj_type to its configured entropy group, e.g. victim/fake_victim -> Victim.

    obj_types not listed in any group (e.g. "other", "offscreen") pass through unchanged.
    """
    for group_name, members in groups.items():
        if obj_type in members:
            return group_name
    return obj_type


def run_entropy_grouped(cfg: dict) -> pd.DataFrame:
    """Compute SGE and GTE using one consistent AOI grouping (cfg["entropy_groups"])
    for both metrics, from object_aoi_fixations.csv (already-labeled fixations).

    Fixations outside the configured groups (e.g. wall/empty "other", offscreen)
    are excluded from both metrics, so SGE and GTE regard the exact same AOIs.

    Requires victim_aoi.run_object_aoi to have been run first.
    """
    processed = Path(cfg["paths"]["processed"])
    fix_all = pd.read_csv(processed / "object_aoi_fixations.csv")
    groups = cfg.get("entropy_groups", {})
    gte_types = list(groups.keys())

    fix_all["obj_type"] = fix_all["obj_type"].apply(lambda t: regroup_obj_type(t, groups))
    fix_all = fix_all[fix_all["obj_type"].isin(gte_types)]

    rows = []
    for (sid, trial, run), group in fix_all.groupby(["subject", "trial", "run"]):
        group = group.sort_values("start_ms")
        gte_matrix = build_transition_matrix(group, gte_types)

        rows.append({
            "subject": sid,
            "trial": trial,
            "run": run,
            "sge": sge(group),
            "gte": gte(gte_matrix),
        })

    ent_df = pd.DataFrame(rows)
    out = processed / "entropy_features_grouped.csv"
    ent_df.to_csv(out, index=False)
    print(f"Saved {len(ent_df)} rows -> {out}")
    return ent_df
