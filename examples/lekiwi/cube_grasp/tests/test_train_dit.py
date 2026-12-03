"""Tests for the training launcher's argument handling (no training)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from train_dit import DEFAULTS, build_argv  # noqa: E402


def test_defaults_are_used_when_nothing_given():
    argv = build_argv([])
    assert f"--dataset.repo_id={DEFAULTS['dataset.repo_id']}" in argv
    assert "--policy.type=multi_task_dit" in argv
    assert len(argv) == len(DEFAULTS)


def test_user_arguments_override_defaults():
    argv = build_argv(["--steps=500", "--batch_size=4"])
    assert "--steps=500" in argv and "--batch_size=4" in argv
    assert f"--steps={DEFAULTS['steps']}" not in argv
    assert f"--batch_size={DEFAULTS['batch_size']}" not in argv


def test_resume_passes_arguments_through_unchanged():
    args = ["--resume=true", "--config_path=x/train_config.json"]
    assert build_argv(args) == args
