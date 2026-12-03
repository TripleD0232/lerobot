"""Tests for the real-robot recording helpers (no robot needed)."""

import socket
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from record_real import DEFAULT_TASKS, handle_key, host_reachable  # noqa: E402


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
    base = {"exit_early": False, "rerecord_episode": False, "stop_recording": False}
    return {**base, "recording": False, "selected": None, "split_to": None, **flags}


def test_after_episode_saves_by_default_and_on_stop():
    from record_real import after_episode

    assert after_episode(_events()) == "save"
    assert after_episode(_events(stop_recording=True)) == "save"  # Esc keeps what was recorded


def test_after_episode_discards_on_left_arrow():
    from record_real import after_episode

    assert after_episode(_events(rerecord_episode=True)) == "discard"


def test_clear_flags_returns_fresh_flags_and_keeps_stop():
    from record_real import clear_flags

    events = _events(exit_early=True, rerecord_episode=True, stop_recording=True, split_to=2, selected=1)
    clear_flags(events)
    assert events == _events(stop_recording=True, selected=1)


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


TASKS = ["Grab the red cube", "Grab the blue cube", "Put the cube in the basket"]


def _run_session(monkeypatch, keys, num_episodes, no_display=False):
    """Each run_phase call plays one item of `keys`: a list of key names pressed during that phase."""
    import argparse

    import record_real

    events = _events()
    phases = []
    displays = []
    script = iter(keys)

    def fake_run_phase(robot, events_, processors, teleops, dataset, seconds, task, display=True):
        displays.append(display)
        phases.append(("record" if dataset is not None else "wait", task))
        for name in next(script):
            handle_key(name, events_, TASKS)
            if events_["exit_early"]:
                break

    monkeypatch.setattr(record_real, "run_phase", fake_run_phase)
    monkeypatch.setattr(record_real, "make_default_processors", lambda: None)
    dataset = _FakeDataset()
    args = argparse.Namespace(
        num_episodes=num_episodes, tasks=TASKS, episode_time=60.0, no_display=no_display
    )
    saved = record_real.record_session(None, events, [], dataset, args)
    _run_session.displays = displays
    return saved, dataset, phases


def _recorded(phases):
    return [t for p, t in phases if p == "record"]


def test_digit_selects_task_then_right_starts(monkeypatch):
    saved, dataset, phases = _run_session(monkeypatch, [["2", "right"], ["right"]], num_episodes=1)
    assert saved == 1 and dataset.meta.total_episodes == 1
    assert [p for p, _ in phases] == ["wait", "record"]
    assert _recorded(phases) == ["Grab the blue cube"]


def test_right_without_a_task_does_not_start(monkeypatch):
    saved, _, phases = _run_session(monkeypatch, [["right"], ["1", "right"], ["right"]], num_episodes=1)
    assert saved == 1
    assert [p for p, _ in phases] == ["wait", "wait", "record"]


def test_task_must_be_chosen_again_for_each_episode(monkeypatch):
    keys = [["1", "right"], ["right"], ["right"], ["3", "right"], ["right"]]
    saved, _, phases = _run_session(monkeypatch, keys, num_episodes=2)
    assert saved == 2
    assert _recorded(phases) == ["Grab the red cube", "Put the cube in the basket"]


def test_digit_while_recording_saves_and_starts_that_task_at_once(monkeypatch):
    # pick, then press 3 mid-motion: the pick is saved and the place episode starts with no wait
    saved, dataset, phases = _run_session(monkeypatch, [["1", "right"], ["3"], ["right"]], num_episodes=2)
    assert saved == 2 and dataset.meta.total_episodes == 2
    assert [p for p, _ in phases] == ["wait", "record", "record"]
    assert _recorded(phases) == ["Grab the red cube", "Put the cube in the basket"]


def test_left_discards_and_keeps_the_task_selected(monkeypatch):
    keys = [["2", "right"], ["left"], ["right"], ["right"]]
    saved, dataset, phases = _run_session(monkeypatch, keys, num_episodes=1)
    assert saved == 1 and dataset.cleared == 1
    assert _recorded(phases) == ["Grab the blue cube", "Grab the blue cube"]


def test_left_while_waiting_is_ignored(monkeypatch):
    saved, _, phases = _run_session(monkeypatch, [["1", "left"], ["right"], ["right"]], num_episodes=1)
    assert saved == 1
    assert [p for p, _ in phases] == ["wait", "wait", "record"]


def test_esc_while_waiting_stops_without_recording(monkeypatch):
    saved, dataset, phases = _run_session(monkeypatch, [["esc"]], num_episodes=3)
    assert saved == 0 and dataset.meta.total_episodes == 0
    assert [p for p, _ in phases] == ["wait"]


def test_esc_during_episode_keeps_it(monkeypatch):
    saved, dataset, _ = _run_session(monkeypatch, [["1", "right"], ["esc"]], num_episodes=3)
    assert saved == 1 and dataset.meta.total_episodes == 1


def test_split_stops_at_num_episodes(monkeypatch):
    saved, _, phases = _run_session(monkeypatch, [["1", "right"], ["3"]], num_episodes=1)
    assert saved == 1 and _recorded(phases) == ["Grab the red cube"]


def test_handle_key_ignores_out_of_range_digits_and_letters():
    events = _events()
    for name in ["0", "4", "9", "r", "n", "q", "w"]:  # r/n/q must not discard/skip/quit: r is base speed-up
        handle_key(name, events, TASKS)
    assert events == _events()


def test_default_tasks_cover_each_color_and_the_basket():
    assert DEFAULT_TASKS == [
        "Grab the red cube",
        "Grab the green cube",
        "Grab the blue cube",
        "Put the cube in the basket",
    ]


def test_parse_tasks_limits_to_nine():
    from record_real import check_tasks

    with pytest.raises(SystemExit):
        check_tasks([f"task {i}" for i in range(10)])
    with pytest.raises(SystemExit):
        check_tasks(["a", "a"])
    check_tasks(["a", "b"])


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
    _run_session(monkeypatch, [["1", "right"], ["right"]], num_episodes=1, no_display=True)
    assert _run_session.displays == [False, False]
    _run_session(monkeypatch, [["1", "right"], ["right"]], num_episodes=1)
    assert _run_session.displays == [True, True]


class _Device:
    def __init__(self, connected=True, fail=False):
        self.is_connected = connected
        self.fail = fail
        self.disconnected = False

    def disconnect(self):
        if self.fail:
            raise RuntimeError("boom")
        self.disconnected = True
        self.is_connected = False


def test_disconnect_all_skips_already_disconnected_and_survives_errors():
    from record_real import disconnect_all

    keyboard = _Device(connected=False)  # KeyboardTeleop disconnects itself on Esc
    broken = _Device(fail=True)
    leader = _Device()
    disconnect_all([keyboard, broken, leader])
    assert not keyboard.disconnected
    assert leader.disconnected  # the error on `broken` did not stop the rest
