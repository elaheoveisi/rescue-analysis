"""analysis/prepare_data/data.py — Subject processing and trial iteration."""

import os
from pathlib import Path

import pyxdf

from .h5 import open_store
from .parse import get_stream, split_streams_by_trial, xdf_path


def process_subject(subject_id: str, cfg: dict) -> dict[str, dict[int, dict]]:
    """Parse one subject's XDF and return trial data split by episode.

    Returns:
        {trial_id: {run_num: {"game": DataFrame, "eye_tracking": DataFrame}}}
    """
    streams, _ = pyxdf.load_xdf(str(xdf_path(subject_id, cfg)))
    game_stream = get_stream(streams, cfg["xdf"]["game_stream"])
    eye_stream = get_stream(streams, cfg["xdf"]["eye_stream"])
    return split_streams_by_trial(game_stream, eye_stream, cfg)


def missing_xdf_files(subjects: list[str], cfg: dict) -> list[str]:
    """Return the XDF paths that `subjects` are configured to use but do not have.

    Checked up front because pd.HDFStore opens data.h5 in "w" mode, which truncates
    it: a build that dies on an absent recording would otherwise leave the only
    existing h5 destroyed.

    Args:
        subjects: Participant ids that the pipeline is configured to process.
        cfg: Loaded config; supplies cfg["paths"]["raw"] for xdf_path.

    Returns:
        Missing paths as strings, in the order the subjects were given.
    """
    return [str(path) for path in (xdf_path(s, cfg) for s in subjects) if not path.exists()]


def split_all_data_by_trial(cfg: dict) -> dict:
    """Process all subjects and return a nested dict saved to a single HDF5 file.

    Structure: {subject_id: {trial: {run_num: {"game": DataFrame, "eye_tracking": DataFrame}}}}
    Saved to cfg["paths"]["processed"]/data.h5 with keys
    /{subject_id}/{trial}/run_{n}/game and /{subject_id}/{trial}/run_{n}/eye_tracking.

    Raises:
        FileNotFoundError: If any configured subject's XDF is absent. Raised before
            the store is touched, and the build goes to a temporary file that is
            swapped in only on success, so a failed run leaves the previous data.h5
            intact.
    """
    subjects = [str(s) for s in cfg.get("sub", [])]
    trials = [str(t) for t in cfg.get("trials", [])]

    missing = missing_xdf_files(subjects, cfg)
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} configured XDF file(s) are missing, so data.h5 cannot be "
            "rebuilt; the existing file was left untouched. Missing:\n  "
            + "\n  ".join(missing)
        )

    processed_dir = Path(cfg["paths"]["processed"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    h5_path = processed_dir / "data.h5"
    tmp_path = h5_path.with_name(f"{h5_path.name}.tmp")

    result: dict = {}

    try:
        with open_store(tmp_path) as store:
            for sid in subjects:
                print(f"Reading data of {sid}")
                result[sid] = {}

                for trial_id, runs in process_subject(sid, cfg).items():
                    trial = next((t for t in trials if t in trial_id), None)
                    if trial is None:
                        continue
                    result[sid][trial] = runs
                    for run_num, streams in runs.items():
                        store[f"/{sid}/{trial}/run_{run_num}/game"] = streams["game"]
                        store[f"/{sid}/{trial}/run_{run_num}/eye_tracking"] = streams[
                            "eye_tracking"
                        ]

        os.replace(tmp_path, h5_path)
    finally:
        # No-op once the swap succeeded; clears the partial file after a failure.
        tmp_path.unlink(missing_ok=True)

    print(f"Saving the data at {h5_path}")
    return result
