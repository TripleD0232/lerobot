# !/usr/bin/env python

# Record teleoperated LeKiwi demonstrations on the REAL robot (Raspberry Pi host).
# The SO-101 leader arm drives the arm, the laptop keyboard drives the base.
#
# 1. On the Pi (ssh), start the host (command also in lekiwi_setup.HOST_COMMAND):
#      python -m lerobot.robots.lekiwi.lekiwi_host --robot.id=rll_lekiwi --host.connection_time_s=3600 ...
#    connection_time_s is how long the host stays up (s); raise it for long sessions.
# 2. On the laptop:
#      python examples/lekiwi/record_real.py                              # default task menu
#      python examples/lekiwi/record_real.py --resume --num-episodes 20   # add 20 more to the same dataset
#      python examples/lekiwi/record_real.py --tasks "Grab the cube" "Put the cube in the basket"
#
# Each episode gets the task you choose from the numbered menu (--tasks, up to 9). Nothing is recorded
# until you start: between episodes you can teleop freely to set up the scene.
# Pick-and-place in one motion, labeled as two episodes: choose "Grab the red cube", start, grab it,
# then press the number of "Put the cube in the basket" while holding it. The grab is saved and the
# place episode starts right away (keep the leader arm still while "Saving..." is shown).
#
# Keys (laptop, caught in ANY window, so don't type elsewhere while recording):
#   1-9         = waiting: choose the task / recording: save this episode and start that task at once
#   Right arrow = start (once a task is chosen) / finish and save the current episode
#   Left arrow  = discard the current episode (the same task stays chosen)
#   Esc         = stop (everything saved so far is kept)
#   w/s/a/d z/x = drive the base, r/f = base speed
#
# Data goes to ~/.cache/huggingface/lerobot/<repo-id>; --push uploads it (private) to the Hugging Face Hub.

import argparse
import contextlib
import json
import os
import select
import socket
import sys
import threading
from collections.abc import Iterator, Sequence
from pathlib import Path

try:
    import termios
except ImportError:  # Windows
    termios = None  # type: ignore[assignment]

from lekiwi_setup import CAMERAS, HOST_COMMAND, KEYBOARD_ID, LEADER_ID, LEADER_PORT, REAL_ROBOT_IP, ROBOT_ID
from record_grab_cube import create_dataset, run_phase

from lerobot.datasets import LeRobotDataset
from lerobot.processor import make_default_processors
from lerobot.robots.lekiwi import LeKiwiClient, LeKiwiClientConfig
from lerobot.robots.lekiwi.config_lekiwi import LeKiwiHostConfig
from lerobot.teleoperators.keyboard import KeyboardTeleop, KeyboardTeleopConfig
from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig
from lerobot.utils.constants import HF_LEROBOT_HOME
from lerobot.utils.keyboard_input import TerminalKeyListener, apply_recording_control, create_key_listener
from lerobot.utils.visualization_utils import init_rerun

sys.path.insert(0, str(Path(__file__).resolve().parent / "cube_grasp"))
from task_spec import COLORS, canonical_instruction  # noqa: E402

DEFAULT_TASKS = [*(canonical_instruction(c) for c in COLORS), "Put the cube in the basket"]
MAX_TASKS = 9  # one digit key each
# Encode videos while recording so saving an episode takes ~1 s instead of several seconds
# (the robot is not driven while saving). Never drop frames: video and data must stay aligned.
ENCODING = {"streaming_encoding": True, "encoder_drop_on_full": False}

DEFAULT_REPO_ID = "jjjff/lekiwi_grab_color_cube_real"
STOP_BASE = {"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}
WAIT_FOREVER_S = 24 * 3600.0  # the wait between episodes ends only on a key press


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record teleoperated demonstrations on the real LeKiwi.")
    parser.add_argument("--ip", default=REAL_ROBOT_IP, help=f"Pi's IP (default: {REAL_ROBOT_IP}).")
    parser.add_argument(
        "--leader-port", default=LEADER_PORT, help=f"Leader arm port (default: {LEADER_PORT})."
    )
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--root", type=Path, default=None, help="Dataset folder (default: HF cache).")
    parser.add_argument("--num-episodes", type=int, default=30, help="Episodes to record in this session.")
    parser.add_argument(
        "--episode-time",
        type=float,
        default=60.0,
        help="Max seconds per episode (RIGHT ARROW ends it sooner).",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=DEFAULT_TASKS,
        help="Task menu, chosen with keys 1-9 (default: %(default)s).",
    )
    parser.add_argument("--resume", action="store_true", help="Append to an existing dataset.")
    parser.add_argument("--push", action="store_true", help="Upload to the Hub (private) at the end.")
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="No Rerun camera view (lighter loop if it can't keep 30 Hz).",
    )
    args = parser.parse_args()
    check_tasks(args.tasks)
    return args


def check_tasks(tasks: Sequence[str]) -> None:
    if not 1 <= len(tasks) <= MAX_TASKS:
        raise SystemExit(f"--tasks takes 1 to {MAX_TASKS} tasks (one per digit key), got {len(tasks)}.")
    if len(set(tasks)) != len(tasks):
        raise SystemExit("--tasks has duplicates.")


def task_menu(tasks: Sequence[str]) -> str:
    return "\n".join(f"  {i}: {t}" for i, t in enumerate(tasks, start=1))


def new_events() -> dict:
    """Shared state between the key listener and the session (record_loop reads the first three)."""
    return {
        "exit_early": False,
        "rerecord_episode": False,
        "stop_recording": False,
        "recording": False,  # set by the session: digits mean "choose" when waiting, "split" when recording
        "selected": None,  # task index chosen while waiting
        "split_to": None,  # task index to start right after saving the current episode
    }


def handle_key(name: str, events: dict, tasks: Sequence[str]) -> None:
    """Key listener callback. Only arrows, Esc and digits: the letters lerobot also maps (r = re-record)
    are base keys here (r = speed up), so they must not discard the episode."""
    if name in ("right", "left", "esc"):
        apply_recording_control(name, events)
        return
    if not (len(name) == 1 and name.isdigit()) or not 1 <= int(name) <= len(tasks):
        return
    index = int(name) - 1
    if events["recording"]:
        events["split_to"] = index
        events["exit_early"] = True
        print(f"-> saving, then starting {name}: {tasks[index]}")
    else:
        events["selected"] = index
        print(f"Task {name}: {tasks[index]}   (RIGHT ARROW to start)")


@contextlib.contextmanager
def keys_not_echoed() -> Iterator[None]:
    """Keeps the keys pressed while recording (digits, arrows as ^[[C, w/a/s/d) out of the terminal.

    The global (pynput) key listener still gets every key; the terminal just stops printing them.
    Nothing else reads stdin then, so a thread discards the typed bytes as they arrive, and whatever
    is left on exit is dropped instead of landing on the shell prompt. Ctrl+C still works (ISIG stays
    on). No-op when stdin is not a terminal or on Windows.
    """
    if termios is None or not sys.stdin.isatty():
        yield
        return
    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    quiet = termios.tcgetattr(fd)
    quiet[3] &= ~(termios.ECHO | termios.ICANON)  # index 3 = local flags
    termios.tcsetattr(fd, termios.TCSANOW, quiet)
    stop = threading.Event()

    def discard() -> None:
        while not stop.is_set():
            if select.select([fd], [], [], 0.1)[0]:
                with contextlib.suppress(OSError):
                    os.read(fd, 1024)

    drain = threading.Thread(target=discard, daemon=True)
    drain.start()
    try:
        yield
    finally:
        stop.set()
        drain.join(timeout=0.5)
        termios.tcflush(fd, termios.TCIFLUSH)
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)


def host_reachable(ip: str, ports: Sequence[int], timeout_s: float) -> bool:
    """Whether a TCP connection to every port succeeds (the host's ZMQ sockets are listening)."""
    for port in ports:
        try:
            with socket.create_connection((ip, port), timeout=timeout_s):
                pass
        except OSError:
            return False
    return True


def check_host(ip: str) -> None:
    host = LeKiwiHostConfig()
    ports = [host.port_zmq_cmd, host.port_zmq_observations]
    if not host_reachable(ip, ports, timeout_s=3.0):
        raise SystemExit(
            f"Cannot reach the LeKiwi host at {ip} (ports {ports}).\n"
            f"  - Is the Pi on and on the same network?  ping {ip}\n"
            f"  - Is the host running on the Pi? Start it with:\n      {HOST_COMMAND}"
        )


def stop_base(robot: LeKiwiClient) -> None:
    """Stops the wheels while holding the arm where it is."""
    try:
        arm = {k: v for k, v in robot.get_observation().items() if k.endswith(".pos")}
        robot.send_action({**arm, **STOP_BASE})
    except Exception as e:  # cleanup must go on even if the link is already gone
        print(f"Could not send the stop command: {e}")


def disconnect_all(devices) -> None:
    """Disconnects each device that is still connected; an error on one doesn't stop the rest.
    (KeyboardTeleop disconnects itself when Esc is pressed.)"""
    for device in devices:
        if not device.is_connected:
            continue
        try:
            device.disconnect()
        except Exception as e:
            print(f"Could not disconnect {type(device).__name__}: {e}")


def dataset_root(repo_id: str, root: Path | None) -> Path:
    """Where the dataset lives on disk: --root, or the Hugging Face cache."""
    return Path(root) if root is not None else HF_LEROBOT_HOME / repo_id


def check_dataset_choice(root: Path, resume: bool) -> None:
    """Exits with a clear message when --resume does not match whether the dataset already exists."""
    info = root / "meta" / "info.json"
    if info.exists() and not resume:
        episodes = json.loads(info.read_text()).get("total_episodes", "?")
        raise SystemExit(
            f"A dataset already exists at {root} ({episodes} episodes).\n"
            "  - add --resume to record more episodes into it, or\n"
            "  - pass another --repo-id to start a new dataset."
        )
    if resume and not info.exists():
        raise SystemExit(f"No dataset at {root}: nothing to resume. Drop --resume to create it.")


def open_dataset(robot: LeKiwiClient, args: argparse.Namespace) -> LeRobotDataset:
    if args.resume:
        return LeRobotDataset.resume(args.repo_id, root=args.root, image_writer_threads=4, **ENCODING)
    return create_dataset(robot, args.repo_id, args.root, **ENCODING)


def after_episode(events: dict) -> str:
    """'discard' if Left arrow was pressed during the episode, else 'save' (Esc keeps what was recorded)."""
    return "discard" if events["rerecord_episode"] else "save"


def clear_flags(events: dict) -> None:
    """Resets the per-episode key flags in place (the key listener holds this dict); keeps Esc and the
    chosen task."""
    events["exit_early"] = False
    events["rerecord_episode"] = False
    events["split_to"] = None


def wait_for_start(robot, events, processors, teleops, tasks, display: bool = True) -> int | None:
    """Teleop without recording until a task is chosen and Right arrow pressed; returns the task index,
    or None on Esc. Left arrow is ignored here."""
    events["recording"] = False
    while not events["stop_recording"]:
        clear_flags(events)
        label = tasks[events["selected"]] if events["selected"] is not None else "choose a task"
        run_phase(robot, events, processors, teleops, None, WAIT_FOREVER_S, label, display)
        if events["stop_recording"] or events["rerecord_episode"]:
            continue
        if events["selected"] is None:
            print("Choose a task first (number key), then RIGHT ARROW.")
            continue
        return events["selected"]
    return None


def record_session(robot, events, teleops, dataset, args) -> int:
    """Records up to args.num_episodes episodes, each with a task chosen by key; returns how many were saved."""
    processors = make_default_processors()
    display = not args.no_display
    tasks = args.tasks
    recorded = 0
    chained = None  # task index started by a digit pressed during the previous episode
    while recorded < args.num_episodes and not events["stop_recording"]:
        index = dataset.meta.total_episodes
        if chained is None:
            print()
            print(f"===== Next: episode {index} ({recorded + 1}/{args.num_episodes}) =====")
            print(task_menu(tasks))
            print(
                "Set up the scene (teleop works). Number key = choose task, RIGHT ARROW = start, ESC = quit."
            )
            task_index = wait_for_start(robot, events, processors, teleops, tasks, display)
            if task_index is None:
                break
        else:
            task_index, chained = chained, None
        task = tasks[task_index]

        clear_flags(events)
        events["recording"] = True
        print(
            f"RECORDING episode {index}: {task}  (RIGHT = save, LEFT = discard, "
            f"number = save and start that task, max {args.episode_time:.0f}s)"
        )
        run_phase(robot, events, processors, teleops, dataset, args.episode_time, task, display)
        events["recording"] = False

        if after_episode(events) == "discard":
            dataset.clear_episode_buffer()
            events["selected"] = task_index  # Right arrow records the same task again
            print(f"Discarded; episode {index} will be recorded again.")
            clear_flags(events)
            continue
        split_to = events["split_to"]
        print("Saving...")
        dataset.save_episode()
        recorded += 1
        events["selected"] = None  # the next episode's task must be chosen again
        print(f"Saved episode {index}: {task}")
        if split_to is not None and not events["stop_recording"]:
            if recorded < args.num_episodes:
                chained = split_to
            else:
                print(f"Reached --num-episodes {args.num_episodes}; '{tasks[split_to]}' was not recorded.")
    return recorded


def main():
    args = parse_args()
    check_dataset_choice(dataset_root(args.repo_id, args.root), args.resume)
    check_host(args.ip)

    robot = LeKiwiClient(LeKiwiClientConfig(remote_ip=args.ip, id=ROBOT_ID, cameras=CAMERAS))
    leader_arm = SO101Leader(SO101LeaderConfig(port=args.leader_port, id=LEADER_ID))
    keyboard = KeyboardTeleop(KeyboardTeleopConfig(id=KEYBOARD_ID))
    robot.connect()
    leader_arm.connect()
    keyboard.connect()
    # Only now, so a failed connection doesn't leave an empty dataset folder behind.
    dataset = open_dataset(robot, args)
    print(f"Dataset {args.repo_id} at {dataset.root}: {dataset.meta.total_episodes} episodes so far")
    events = new_events()
    listener = create_key_listener(lambda name: handle_key(name, events, args.tasks))
    if not args.no_display:
        init_rerun(session_name="lekiwi_record_real")

    # The terminal key listener (Wayland/headless fallback) reads stdin and turns echo off itself.
    quiet_terminal = (
        contextlib.nullcontext() if isinstance(listener, TerminalKeyListener) else keys_not_echoed()
    )

    recorded = 0
    try:
        with quiet_terminal:
            recorded = record_session(robot, events, [leader_arm, keyboard], dataset, args)
    finally:
        print("Stopping...")
        if dataset.has_pending_frames():
            dataset.clear_episode_buffer()
        if robot.is_connected:
            stop_base(robot)
        disconnect_all([robot, leader_arm, keyboard])
        if listener is not None:
            listener.stop()
        dataset.finalize()  # must run: it closes the data/metadata files of the saved episodes
        print(f"Saved {recorded} new episodes ({dataset.meta.total_episodes} total) to {dataset.root}")
        if args.push and recorded > 0:
            dataset.push_to_hub(private=True, tags=["lekiwi", "real", "teleop"])


if __name__ == "__main__":
    main()
