"""Tests for features/grid.py camera bounds, and utils.skip_run."""

import pandas as pd
import pytest

from features.grid import cam_bounds
from utils import ColorPrint, skip_run


class TestCamBounds:
    def test_uses_the_recorded_viewport_when_present(self):
        row = pd.Series(
            {
                "cam_top_x": 100,
                "cam_top_y": 200,
                "cam_view_w": 13,
                "cam_view_h": 13,
                "room_size": 8,
                "agent_x": 0,
                "agent_y": 0,
            }
        )
        assert cam_bounds(row) == (100, 200, 113, 213)

    def test_falls_back_to_the_agent_room_crop(self):
        # RoomGrid rooms share one wall, so room origins advance by room_size - 1:
        # agent (9, 20) sits in the room whose origin is (7, 14), cropped to size 8.
        row = pd.Series({"room_size": 8, "agent_x": 9, "agent_y": 20})
        assert cam_bounds(row) == (7, 14, 15, 22)

    def test_agent_in_the_first_room(self):
        row = pd.Series({"room_size": 8, "agent_x": 0, "agent_y": 0})
        assert cam_bounds(row) == (0, 0, 8, 8)

    def test_a_null_camera_column_falls_back_to_the_room_crop(self):
        row = pd.Series(
            {
                "cam_top_x": None,
                "cam_top_y": 0,
                "cam_view_w": 13,
                "cam_view_h": 13,
                "room_size": 8,
                "agent_x": 0,
                "agent_y": 0,
            }
        )
        assert cam_bounds(row) == (0, 0, 8, 8)

    @pytest.mark.parametrize(
        "room_size,agent_x,agent_y",
        [(1, 0, 0), (0, 0, 0), (-3, 0, 0), (8, -1, 0), (8, 0, -1)],
    )
    def test_invalid_geometry_raises_instead_of_silently_mislabeling(
        self, room_size, agent_x, agent_y
    ):
        row = pd.Series({"room_size": room_size, "agent_x": agent_x, "agent_y": agent_y})
        with pytest.raises(ValueError, match="Invalid room geometry"):
            cam_bounds(row)


class TestSkipRun:
    def test_run_flag_executes_the_block(self):
        ran = []
        with skip_run("run", "step") as check, check():
            ran.append(True)
        assert ran == [True]

    def test_skip_flag_leaves_the_block_untouched(self):
        ran = []
        with skip_run("skip", "step") as check, check():
            ran.append(True)
        assert ran == []

    def test_skipping_swallow_only_its_own_exception(self):
        # The block still runs normally under "run", so the context manager is reusable.
        with skip_run("run", "step") as check, check():
            value = 1
        assert value == 1

    def test_a_real_error_inside_the_block_still_propagates(self):
        with pytest.raises(RuntimeError):
            with skip_run("run", "step") as check, check():
                raise RuntimeError("boom")

    def test_unrecognised_flags_are_treated_as_run(self):
        ran = []
        with skip_run("", "step") as check, check():
            ran.append(True)
        assert ran == [True]


class TestColorPrint:
    def test_skip_and_warn_write_ansi_codes_to_stderr(self, capsys):
        ColorPrint.print_skip("gone")
        ColorPrint.print_warn("careful")
        err = capsys.readouterr().err
        assert "\x1b[88m" in err and "gone" in err
        assert "\x1b[1;33m" in err and "careful" in err

    def test_run_writes_to_stdout_and_resets_color(self, capsys):
        ColorPrint.print_run("doing")
        out = capsys.readouterr().out
        assert out == "\x1b[1;32mdoing\x1b[0m\n"

    def test_messages_are_stripped_of_surrounding_whitespace(self, capsys):
        ColorPrint.print_run("  padded  ")
        assert "padded" in capsys.readouterr().out
