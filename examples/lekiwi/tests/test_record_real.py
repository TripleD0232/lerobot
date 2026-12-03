"""Tests for the real-robot recording helpers (no robot needed)."""

import socket
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from record_real import episode_task, host_reachable  # noqa: E402


def test_episode_task_cycles_colors_with_sim_wording():
    colors = ["red", "green", "blue"]
    tasks = [episode_task(i, colors, None) for i in range(6)]
    assert tasks == [
        "Grab the red cube",
        "Grab the green cube",
        "Grab the blue cube",
        "Grab the red cube",
        "Grab the green cube",
        "Grab the blue cube",
    ]


def test_episode_task_continues_after_resume():
    assert episode_task(4, ["red", "green", "blue"], None) == "Grab the green cube"


def test_fixed_task_overrides_colors():
    assert episode_task(7, ["red"], "Push the cube") == "Push the cube"


def test_episode_task_rejects_unknown_color():
    with pytest.raises(ValueError):
        episode_task(0, ["purple"], None)


def test_host_reachable_true_for_listening_port():
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        port = server.getsockname()[1]
        assert host_reachable("127.0.0.1", [port], timeout_s=1.0)


def test_host_reachable_false_for_closed_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]  # bound but not listening: connections are refused
        assert not host_reachable("127.0.0.1", [port], timeout_s=0.5)


def _events(**flags):
    return {"exit_early": False, "rerecord_episode": False, "stop_recording": False, **flags}


def test_after_episode_saves_by_default_and_on_stop():
    from record_real import after_episode

    assert after_episode(_events()) == "save"
    assert after_episode(_events(stop_recording=True)) == "save"  # Esc keeps what was recorded


def test_after_episode_discards_on_left_arrow():
    from record_real import after_episode

    assert after_episode(_events(rerecord_episode=True)) == "discard"


def test_clear_flags_returns_fresh_flags_and_keeps_stop():
    from record_real import clear_flags

    events = _events(exit_early=True, rerecord_episode=True, stop_recording=True)
    clear_flags(events)
    assert events == _events(stop_recording=True)


class _FakeMeta:
    def __init__(self):
        self.total_episodes = 0


class _FakeDataset:
    def __init__(self):
        self.meta = _FakeMeta()
        self.cleared = 0

    def save_episode(self):
        self.meta.total_episodes += 1

    def clear_episode_buffer(self):
        self.cleared += 1


def _run_session(monkeypatch, keys, num_episodes, no_display=False):
    """Plays one key per run_phase call: 'right', 'left', 'esc' or None (phase timed out)."""
    import argparse

    import record_real

    events = _events()
    phases = []
    displays = []
    script = iter(keys)

    def fake_run_phase(robot, events_, processors, teleops, dataset, seconds, task, display=True):
        displays.append(display)
        phases.append(("record" if dataset is not None else "wait", task))
        key = next(script)
        if key == "left":
            events_.update(rerecord_episode=True, exit_early=True)
        elif key == "esc":
            events_.update(stop_recording=True, exit_early=True)

    monkeypatch.setattr(record_real, "run_phase", fake_run_phase)
    monkeypatch.setattr(record_real, "make_default_processors", lambda: None)
    dataset = _FakeDataset()
    args = argparse.Namespace(
        num_episodes=num_episodes,
        colors=["red", "green"],
        task=None,
        episode_time=60.0,
        no_display=no_display,
    )
    saved = record_real.record_session(None, events, [], dataset, args)
    _run_session.displays = displays
    return saved, dataset, phases


def test_session_waits_for_key_before_each_episode(monkeypatch):
    saved, dataset, phases = _run_session(monkeypatch, ["right", "right", "right", "right"], num_episodes=2)
    assert saved == 2 and dataset.meta.total_episodes == 2
    assert [p for p, _ in phases] == ["wait", "record", "wait", "record"]
    assert [t for p, t in phases if p == "record"] == ["Grab the red cube", "Grab the green cube"]


def test_left_discards_and_repeats_the_same_task(monkeypatch):
    saved, dataset, phases = _run_session(monkeypatch, ["right", "left", "right", "right"], num_episodes=1)
    assert saved == 1 and dataset.cleared == 1
    assert [t for p, t in phases if p == "record"] == ["Grab the red cube", "Grab the red cube"]


def test_left_while_waiting_is_ignored(monkeypatch):
    saved, _, phases = _run_session(monkeypatch, ["left", "right", "right"], num_episodes=1)
    assert saved == 1
    assert [p for p, _ in phases] == ["wait", "wait", "record"]


def test_esc_while_waiting_stops_without_recording(monkeypatch):
    saved, dataset, phases = _run_session(monkeypatch, ["esc"], num_episodes=3)
    assert saved == 0 and dataset.meta.total_episodes == 0
    assert [p for p, _ in phases] == ["wait"]


def test_esc_during_episode_keeps_it(monkeypatch):
    saved, dataset, _ = _run_session(monkeypatch, ["right", "esc"], num_episodes=3)
    assert saved == 1 and dataset.meta.total_episodes == 1


def _make_dataset_dir(root, episodes: int):
    import json

    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps({"total_episodes": episodes}))


def test_check_dataset_choice_new_dataset_ok(tmp_path):
    from record_real import check_dataset_choice

    check_dataset_choice(tmp_path / "new", resume=False)  # does not exist yet: fine


def test_check_dataset_choice_existing_without_resume_explains(tmp_path):
    from record_real import check_dataset_choice

    _make_dataset_dir(tmp_path / "ds", episodes=4)
    with pytest.raises(SystemExit, match="(?s)4 episodes.*--resume"):
        check_dataset_choice(tmp_path / "ds", resume=False)


def test_check_dataset_choice_resume_needs_existing(tmp_path):
    from record_real import check_dataset_choice

    with pytest.raises(SystemExit, match="nothing to resume"):
        check_dataset_choice(tmp_path / "missing", resume=True)
    _make_dataset_dir(tmp_path / "ds", episodes=2)
    check_dataset_choice(tmp_path / "ds", resume=True)


def test_dataset_root_defaults_to_hf_cache():
    from record_real import dataset_root

    from lerobot.utils.constants import HF_LEROBOT_HOME

    assert dataset_root("jjjff/x", None) == HF_LEROBOT_HOME / "jjjff/x"
    assert dataset_root("jjjff/x", Path("D:/data")) == Path("D:/data")


def test_no_display_turns_off_rerun_in_every_phase(monkeypatch):
    _run_session(monkeypatch, ["right", "right"], num_episodes=1, no_display=True)
    assert _run_session.displays == [False, False]
    _run_session(monkeypatch, ["right", "right"], num_episodes=1)
    assert _run_session.displays == [True, True]
