# !/usr/bin/env python

# Run a raw Isaac-GR00T N1.7 checkpoint (trained with NVIDIA's gr00t repo, not lerobot-train) on the
# REAL LeKiwi. lerobot-rollout only loads LeRobot-format checkpoints, so this script loads the raw one
# through LeRobot's GR00T policy (--policy.base_model_path style) and drives the robot itself.
#
# The checkpoint's `new_embodiment` uses 6 values: the 5 arm joints and the gripper, in the same order
# and units as LeKiwi's first 6 state values. The base is not part of the model: it is held at 0 velocity.
# The model predicts 16-step chunks of arm moves relative to the current state; LeRobot's GR00T
# processors turn them into absolute joint targets.
#
# Needs: access to the gated nvidia/Cosmos-Reason2-2B on the Hub (the backbone's config and processor),
# and about 11 GB of GPU memory (weights are loaded in bfloat16).
#
# 1. On the Pi, start the host (command in lekiwi_setup.HOST_COMMAND).
# 2. On the laptop:
#      python examples/lekiwi/run_groot.py --ckpt ~/Downloads/checkpoint-25000
#      python examples/lekiwi/run_groot.py --ckpt ~/Downloads/checkpoint-25000 --display --duration 60
#
# The arm moves on its own once you press Enter. Ctrl+C stops it; the arm then holds where it is.

from __future__ import annotations

import argparse
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from lekiwi_setup import CAMERAS, HOST_COMMAND, REAL_ROBOT_IP, ROBOT_ID

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.groot.configuration_groot import GrootConfig
from lerobot.policies.groot.modeling_groot import GrootPolicy
from lerobot.policies.groot.processor_groot import make_groot_pre_post_processors
from lerobot.robots.lekiwi import LeKiwiClient, LeKiwiClientConfig
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.visualization_utils import init_rerun, log_rerun_data

FPS = 30
# The model's 6 values, in its order (= the first 6 of LeKiwi's state and action).
ARM_KEYS = (
    "arm_shoulder_pan.pos",
    "arm_shoulder_lift.pos",
    "arm_elbow_flex.pos",
    "arm_wrist_flex.pos",
    "arm_wrist_roll.pos",
    "arm_gripper.pos",
)
STOP_BASE = {"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}
CAMERA_KEYS = tuple(CAMERAS)  # ("front", "wrist"): the checkpoint's video keys


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a raw GR00T N1.7 checkpoint on the real LeKiwi.")
    parser.add_argument("--ckpt", type=Path, required=True, help="Raw GR00T N1.7 checkpoint folder.")
    parser.add_argument("--ip", default=REAL_ROBOT_IP, help=f"Pi's IP (default: {REAL_ROBOT_IP}).")
    parser.add_argument("--task", default="Grab the cube", help="Instruction given to the model.")
    parser.add_argument("--duration", type=float, default=30.0, help="Seconds to run (default: 30).")
    parser.add_argument(
        "--replan-at",
        type=int,
        default=8,
        help="Ask for the next chunk when this many steps of the current one are left (default: 8).",
    )
    parser.add_argument("--embodiment-tag", default="new_embodiment")
    parser.add_argument("--display", action="store_true", help="Show cameras and joints in Rerun.")
    parser.add_argument("--yes", action="store_true", help="Start without waiting for Enter.")
    return parser.parse_args(argv)


def make_config(ckpt: Path, embodiment_tag: str) -> GrootConfig:
    cam = {
        f"observation.images.{name}": PolicyFeature(FeatureType.VISUAL, (3, cfg.height, cfg.width))
        for name, cfg in CAMERAS.items()
    }
    return GrootConfig(
        base_model_path=str(ckpt.expanduser()),
        embodiment_tag=embodiment_tag,
        device="cuda",
        dtype=torch.bfloat16,
        input_features={**cam, "observation.state": PolicyFeature(FeatureType.STATE, (len(ARM_KEYS),))},
        output_features={"action": PolicyFeature(FeatureType.ACTION, (len(ARM_KEYS),))},
    )


def to_policy_input(obs: dict, task: str) -> dict:
    """LeKiwi observation -> the frame layout the policy was trained on (as LeRobotDataset returns it):
    images CHW float in [0, 1], state = the 6 arm values. Images are passed in the color order the
    client gives, which is also what recording stored."""
    frame: dict = {
        f"observation.images.{name}": torch.from_numpy(np.ascontiguousarray(obs[name]))
        .permute(2, 0, 1)
        .float()
        / 255.0
        for name in CAMERA_KEYS
    }
    frame["observation.state"] = torch.tensor([float(obs[k]) for k in ARM_KEYS], dtype=torch.float32)
    frame["task"] = task
    return frame


def to_robot_action(row: np.ndarray) -> dict[str, float]:
    """One step of the model's chunk (6 arm values) -> a full LeKiwi action with the base stopped."""
    if row.shape != (len(ARM_KEYS),):
        raise ValueError(f"Expected {len(ARM_KEYS)} action values, got shape {row.shape}")
    return {**{k: float(v) for k, v in zip(ARM_KEYS, row, strict=True)}, **STOP_BASE}


def hold_action(obs: dict) -> dict[str, float]:
    """Keep the arm where it is and stop the base."""
    return {**{k: float(obs[k]) for k in ARM_KEYS}, **STOP_BASE}


class ChunkPlanner:
    """Runs the model in a background thread so the arm keeps moving while the next chunk is computed.

    A chunk predicted from the observation at step s holds absolute targets for steps s, s+1, ...;
    when it arrives at step t, its first t - s steps are already in the past and are skipped.
    """

    def __init__(self, policy: GrootPolicy, preprocessor, postprocessor, task: str):
        self.policy, self.pre, self.post, self.task = policy, preprocessor, postprocessor, task
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.pending: tuple[int, Future] | None = None
        self.chunk: np.ndarray | None = None
        self.index = 0

    def _predict(self, obs: dict) -> np.ndarray:
        with torch.no_grad():
            chunk = self.post(self.policy.predict_action_chunk(self.pre(to_policy_input(obs, self.task))))
        return chunk.reshape(-1, len(ARM_KEYS)).float().cpu().numpy()

    def remaining(self) -> int:
        return 0 if self.chunk is None else len(self.chunk) - self.index

    def request(self, obs: dict, step: int) -> None:
        if self.pending is None:
            self.pending = (step, self.pool.submit(self._predict, obs))

    def collect(self, step: int, wait: bool = False) -> None:
        if self.pending is None:
            return
        started, future = self.pending
        if not (wait or future.done()):
            return
        self.pending = None
        self.chunk = future.result()  # re-raises a model error here, in the control loop
        self.index = min(step - started, len(self.chunk))

    def next_action(self) -> np.ndarray | None:
        if self.remaining() == 0:
            return None
        row = self.chunk[self.index]
        self.index += 1
        return row

    def close(self) -> None:
        self.pool.shutdown(wait=True)


def load_policy(args: argparse.Namespace):
    print(f"Loading GR00T from {args.ckpt} ...")
    config = make_config(args.ckpt, args.embodiment_tag)
    policy = GrootPolicy.from_pretrained(str(args.ckpt.expanduser()), config=config).to("cuda").eval()
    preprocessor, postprocessor = make_groot_pre_post_processors(policy.config)
    print(f"Loaded ({torch.cuda.memory_allocated() / 1e9:.1f} GB on the GPU).")
    return policy, preprocessor, postprocessor


def run(robot: LeKiwiClient, planner: ChunkPlanner, args: argparse.Namespace) -> None:
    # The first prediction is slow (warm-up): compute it before moving.
    obs = robot.get_observation()
    planner.request(obs, step=0)
    planner.collect(step=0, wait=True)

    n_steps = int(args.duration * FPS)
    for step in range(n_steps):
        t0 = time.perf_counter()
        obs = robot.get_observation()
        planner.collect(step)
        if planner.remaining() <= args.replan_at:
            planner.request(obs, step)
        row = planner.next_action()
        # If the next chunk is late, hold still rather than guess.
        action = hold_action(obs) if row is None else to_robot_action(row)
        robot.send_action(action)
        if args.display:
            log_rerun_data(observation=obs, action=action)
        precise_sleep(max(0.0, 1 / FPS - (time.perf_counter() - t0)))


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("GR00T needs a CUDA GPU.")
    policy, preprocessor, postprocessor = load_policy(args)

    robot = LeKiwiClient(LeKiwiClientConfig(remote_ip=args.ip, id=ROBOT_ID, cameras=CAMERAS))
    try:
        robot.connect()
    except Exception as e:
        raise SystemExit(
            f"Could not connect to the LeKiwi host at {args.ip}: {e}\nStart it with:\n  {HOST_COMMAND}"
        ) from e
    if args.display:
        init_rerun(session_name="lekiwi_groot")

    planner = ChunkPlanner(policy, preprocessor, postprocessor, args.task)
    try:
        if not args.yes:
            input(
                f'Task: "{args.task}". The arm will move on its own. Press Enter to start (Ctrl+C to stop)...'
            )
        print(f"Running for up to {args.duration:.0f}s. Ctrl+C to stop.")
        run(robot, planner, args)
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        planner.close()
        if robot.is_connected:
            try:
                robot.send_action(hold_action(robot.get_observation()))
            except Exception as e:  # the link may already be gone
                print(f"Could not send the hold command: {e}")
            robot.disconnect()


if __name__ == "__main__":
    main()
