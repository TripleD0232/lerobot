# !/usr/bin/env python

# Record "grab the cube" demonstrations on LeKiwi: SO-101 leader arm drives the arm, keyboard drives the base.
# Works on the real robot and in the MuJoCo sim.
#
#   Sim:   python examples/lekiwi/cube_grasp/sim_host.py            (terminal 1)
#          python examples/lekiwi/record_grab_cube.py --sim         (terminal 2)
#   Real:  on the Pi, run the command in lekiwi_setup.HOST_COMMAND, then
#          python examples/lekiwi/record_grab_cube.py
#
# While recording (keys read on the laptop):
#   Right arrow : finish the current episode (or the reset period) early
#   Left arrow  : discard and re-record the current episode
#   Esc         : stop recording; everything recorded so far is saved
#   w/s/a/d z/x : drive the base (leave it still if the task doesn't need it)
#
# Datasets are saved under ~/.cache/huggingface/lerobot/<repo-id> (or --root). Sim and real data go to
# different repo ids by default so they never get mixed. Add --push after `hf auth login` to upload.

import argparse
from pathlib import Path

from lekiwi_setup import CAMERAS, KEYBOARD_ID, LEADER_ID, LEADER_PORT, ROBOT_ID, add_target_args, resolve_ip

from lerobot.datasets import LeRobotDataset
from lerobot.processor import make_default_processors
from lerobot.robots.lekiwi import LeKiwiClient, LeKiwiClientConfig
from lerobot.scripts.lerobot_record import record_loop
from lerobot.teleoperators.keyboard import KeyboardTeleop, KeyboardTeleopConfig
from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig
from lerobot.utils.constants import ACTION, OBS_STR
from lerobot.utils.feature_utils import hw_to_dataset_features
from lerobot.utils.keyboard_input import init_keyboard_listener
from lerobot.utils.utils import log_say
from lerobot.utils.visualization_utils import init_rerun

FPS = 30
REAL_REPO_ID = "rll/lekiwi_grab_cube"
SIM_REPO_ID = "rll/lekiwi_grab_cube_sim"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record LeKiwi cube-grasp demonstrations (real or sim).")
    add_target_args(parser)
    parser.add_argument(
        "--leader-port", default=LEADER_PORT, help=f"Leader arm port (default: {LEADER_PORT})."
    )
    parser.add_argument(
        "--repo-id", default=None, help=f"Dataset id (default: {REAL_REPO_ID} / {SIM_REPO_ID})."
    )
    parser.add_argument("--root", type=Path, default=None, help="Dataset folder (default: HF cache).")
    parser.add_argument("--task", default="Grab the cube", help="Task description stored with every frame.")
    parser.add_argument("--num-episodes", type=int, default=50)
    parser.add_argument("--episode-time", type=float, default=20.0, help="Seconds per episode.")
    parser.add_argument(
        "--reset-time", type=float, default=10.0, help="Seconds to reset the scene between episodes."
    )
    parser.add_argument(
        "--push", action="store_true", help="Upload the dataset to the Hugging Face Hub at the end."
    )
    return parser.parse_args()


def run_phase(
    robot, events, processors, teleops, dataset, seconds: float, task: str, display: bool = True
) -> None:
    teleop_action_processor, robot_action_processor, robot_observation_processor = processors
    record_loop(
        robot=robot,
        events=events,
        fps=FPS,
        teleop_action_processor=teleop_action_processor,
        robot_action_processor=robot_action_processor,
        robot_observation_processor=robot_observation_processor,
        dataset=dataset,
        teleop=teleops,
        control_time_s=seconds,
        single_task=task,
        display_data=display,
    )


def create_dataset(robot: LeKiwiClient, repo_id: str, root: Path | None, **kwargs) -> LeRobotDataset:
    features = {
        **hw_to_dataset_features(robot.action_features, ACTION),
        **hw_to_dataset_features(robot.observation_features, OBS_STR),
    }
    return LeRobotDataset.create(
        repo_id=repo_id,
        root=root,
        fps=FPS,
        features=features,
        robot_type=robot.name,
        use_videos=True,
        image_writer_threads=4,
        **kwargs,
    )


def record_episodes(robot, events, teleops, dataset, args) -> int:
    processors = make_default_processors()
    recorded = 0
    while recorded < args.num_episodes and not events["stop_recording"]:
        log_say(f"Recording episode {recorded}")
        run_phase(robot, events, processors, teleops, dataset, args.episode_time, args.task)

        is_last = recorded >= args.num_episodes - 1
        if not events["stop_recording"] and (not is_last or events["rerecord_episode"]):
            log_say("Reset the environment")
            run_phase(robot, events, processors, teleops, None, args.reset_time, args.task)

        if events["rerecord_episode"]:
            log_say("Re-record episode")
            events["rerecord_episode"] = False
            events["exit_early"] = False
            dataset.clear_episode_buffer()
            continue

        dataset.save_episode()
        recorded += 1
    return recorded


def main():
    args = parse_args()
    remote_ip = resolve_ip(args)
    repo_id = args.repo_id or (SIM_REPO_ID if args.sim else REAL_REPO_ID)

    robot = LeKiwiClient(LeKiwiClientConfig(remote_ip=remote_ip, id=ROBOT_ID, cameras=CAMERAS))
    leader_arm = SO101Leader(SO101LeaderConfig(port=args.leader_port, id=LEADER_ID))
    keyboard = KeyboardTeleop(KeyboardTeleopConfig(id=KEYBOARD_ID))
    dataset = create_dataset(robot, repo_id, args.root)
    print(
        f"Recording {args.num_episodes} episodes of {args.episode_time:.0f}s from {remote_ip} into {dataset.root}"
    )

    robot.connect()
    leader_arm.connect()
    keyboard.connect()
    listener, events = init_keyboard_listener()
    init_rerun(session_name="lekiwi_record_grab_cube")

    recorded = 0
    try:
        if not robot.is_connected or not leader_arm.is_connected or not keyboard.is_connected:
            raise ValueError("Robot or teleop is not connected!")
        recorded = record_episodes(robot, events, [leader_arm, keyboard], dataset, args)
    finally:
        log_say("Stop recording")
        robot.disconnect()
        leader_arm.disconnect()
        keyboard.disconnect()
        listener.stop()
        dataset.finalize()
        print(f"Saved {recorded} episodes to {dataset.root}")
        if args.push and recorded > 0:
            dataset.push_to_hub()


if __name__ == "__main__":
    main()
