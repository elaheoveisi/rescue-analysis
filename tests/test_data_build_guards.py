"""Tests for the data.h5 build guards: subject filtering and fail-fast XDF checks."""

import pandas as pd
import pytest

import prepare_data.data as data_mod
from features.extract_features import filter_subjects
from prepare_data.data import missing_xdf_files


def _runs(*sids):
    return {s: {"gemini": {1: {"game": "g", "eye_tracking": "e"}}} for s in sids}


class TestFilterSubjects:
    def test_drops_runs_of_subjects_the_config_excludes(self):
        assert set(filter_subjects(_runs("P001", "P012"), ["P001"])) == {"P001"}

    def test_empty_subject_list_is_a_pass_through(self):
        data = _runs("P001", "P012")
        assert filter_subjects(data, []) is data

    def test_configured_subjects_absent_from_the_h5_are_simply_ignored(self):
        assert set(filter_subjects(_runs("P001"), ["P001", "P999"])) == {"P001"}

    def test_no_overlap_yields_an_empty_dict(self):
        assert filter_subjects(_runs("P001"), ["P002"]) == {}

    def test_trial_and_stream_structure_survive_filtering(self):
        kept = filter_subjects(_runs("P001", "P002"), ["P002"])
        assert kept["P002"]["gemini"][1] == {"game": "g", "eye_tracking": "e"}


def _make_raw(tmp_path, sids):
    for sid in sids:
        leaf = tmp_path / "raw" / f"sub-{sid}" / "ses-S001" / "sarmissiong"
        leaf.mkdir(parents=True)
        (leaf / f"sub-{sid}_ses-S001_task-Default_run-001_sarmissiong.xdf").write_bytes(b"x")


class TestMissingXdfFiles:
    def test_lists_only_the_absent_recordings(self, tmp_path):
        _make_raw(tmp_path, ["P001"])
        missing = missing_xdf_files(["P001", "P002"], {"paths": {"raw": str(tmp_path / "raw")}})
        assert len(missing) == 1
        assert "sub-P002" in missing[0]

    def test_empty_when_every_recording_is_present(self, tmp_path):
        _make_raw(tmp_path, ["P001", "P002"])
        cfg = {"paths": {"raw": str(tmp_path / "raw")}}
        assert missing_xdf_files(["P001", "P002"], cfg) == []


def _seed_h5(path, key):
    with pd.HDFStore(str(path), mode="w") as store:
        store[key] = pd.DataFrame({"a": [1, 2, 3]})


def _h5_keys(path):
    with pd.HDFStore(str(path), mode="r") as store:
        return sorted(store.keys())


def _cfg(tmp_path, sids):
    return {
        "sub": sids,
        "trials": ["gemini"],
        "paths": {"raw": str(tmp_path / "raw"), "processed": str(tmp_path / "processed")},
    }


def _fake_streams(sid, cfg):
    return {
        "trial_detailed_gemini": {
            1: {"game": pd.DataFrame({"g": [1]}), "eye_tracking": pd.DataFrame({"e": [1]})}
        }
    }


class TestSplitAllDataByTrialSafety:
    """A failed rebuild must never destroy the only data.h5 (open_store uses mode="w")."""

    @pytest.fixture()
    def processed(self, tmp_path):
        d = tmp_path / "processed"
        d.mkdir()
        _seed_h5(d / "data.h5", "/P012/gemini/run_1/game")
        return d

    def test_missing_recording_is_refused_before_the_store_is_touched(
        self, tmp_path, processed
    ):
        _make_raw(tmp_path, ["P001"])  # P002 deliberately absent
        with pytest.raises(FileNotFoundError, match="sub-P002"):
            data_mod.split_all_data_by_trial(_cfg(tmp_path, ["P001", "P002"]))
        assert _h5_keys(processed / "data.h5") == ["/P012/gemini/run_1/game"]

    def test_mid_build_failure_leaves_the_previous_file_and_no_partial(
        self, tmp_path, processed, monkeypatch
    ):
        _make_raw(tmp_path, ["P001", "P002"])

        def boom(sid, cfg):
            if sid == "P002":
                raise RuntimeError("simulated parse failure")
            return _fake_streams(sid, cfg)

        monkeypatch.setattr(data_mod, "process_subject", boom)
        with pytest.raises(RuntimeError, match="simulated parse failure"):
            data_mod.split_all_data_by_trial(_cfg(tmp_path, ["P001", "P002"]))

        assert _h5_keys(processed / "data.h5") == ["/P012/gemini/run_1/game"]
        assert not list(processed.glob("*.tmp"))

    def test_a_successful_build_still_replaces_the_whole_file(
        self, tmp_path, processed, monkeypatch
    ):
        _make_raw(tmp_path, ["P001", "P002"])
        monkeypatch.setattr(data_mod, "process_subject", _fake_streams)
        data_mod.split_all_data_by_trial(_cfg(tmp_path, ["P001", "P002"]))

        keys = _h5_keys(processed / "data.h5")
        assert keys == [
            "/P001/gemini/run_1/eye_tracking",
            "/P001/gemini/run_1/game",
            "/P002/gemini/run_1/eye_tracking",
            "/P002/gemini/run_1/game",
        ]
        assert not list(processed.glob("*.tmp"))
