"""Tests for the shared LeKiwi example settings (no robot needed)."""

import argparse
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lekiwi_setup import CAMERAS, REAL_ROBOT_IP, SIM_IP, add_target_args, resolve_ip  # noqa: E402


def _parse(argv):
    parser = argparse.ArgumentParser()
    add_target_args(parser)
    return parser.parse_args(argv)


def test_default_target_is_real_robot():
    assert resolve_ip(_parse([])) == REAL_ROBOT_IP


def test_sim_flag_targets_localhost():
    assert resolve_ip(_parse(["--sim"])) == SIM_IP == "127.0.0.1"


def test_explicit_ip():
    assert resolve_ip(_parse(["--ip", "10.0.0.7"])) == "10.0.0.7"


def test_ip_and_sim_are_mutually_exclusive():
    with pytest.raises(SystemExit):
        _parse(["--sim", "--ip", "10.0.0.7"])


def test_camera_shapes_match_host():
    assert (CAMERAS["front"].height, CAMERAS["front"].width) == (480, 640)
    assert (CAMERAS["wrist"].height, CAMERAS["wrist"].width) == (480, 640)
