"""Closed-loop evaluation of a trained LeKiwi policy on the multi-color cube task, in the MuJoCo sim.

Same scenes as auto_record.py (3 cubes, all visible), but new random layouts (a different seed) and the
canonical instruction "Grab the <color> cube". The policy sees exactly what the dataset recorded (state
plus JPEG'd front/wrist frames) and drives the arm at 30 FPS. Each episode ends as soon as a cube is
lifted, or after --max-seconds; the report gives success / wrong-cube / timeout per color.

    python examples/lekiwi/cube_grasp/eval_policy.py --policy-path outputs/train/<run>/checkpoints/last/pretrained_model
    python examples/lekiwi/cube_grasp/eval_policy.py --policy-path ... --episodes-per-color 3 --view
    python examples/lekiwi/cube_grasp/eval_policy.py --policy-path ... --video-dir outputs/eval_videos
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from auto_record import FPS, MIN_LIFT_M, OTHER_CUBE_MAX_LIFT_M, create_dataset_features, sample_visible_layout
from scripted_policy import HOME_POSE, sample_home_pose
from sim_scene import SyncLeKiwiSim
from task_spec import COLORS, canonical_instruction, classify_outcome, episode_targets, summarize_outcomes

from lerobot.common.control_utils import predict_action
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.utils.constants import ACTION, OBS_STR
from lerobot.utils.feature_utils import build_dataset_frame

HOME_JITTER_DEG = 4.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--policy-path", type=Path, required=True, help="A checkpoint's pretrained_model folder."
    )
    parser.add_argument("--episodes-per-color", type=int, default=10)
    parser.add_argument("--max-seconds", type=float, default=15.0, help="Timeout per episode.")
    parser.add_argument("--seed", type=int, default=12345, help="Use a different seed than the recording.")
    parser.add_argument("--view", action="store_true", help="Open the MuJoCo viewer.")
    parser.add_argument(
        "--video-dir", type=Path, default=None, help="Save an mp4 (front | wrist) per episode."
    )
    parser.add_argument("--output", type=Path, default=None, help="Write the summary JSON here.")
    return parser.parse_args()


def load_policy(path: Path):
    config = PreTrainedConfig.from_pretrained(path)
    policy = get_policy_class(config.type).from_pretrained(path)
    policy.eval()
    preprocessor, postprocessor = make_pre_post_processors(policy_cfg=config, pretrained_path=str(path))
    return policy, preprocessor, postprocessor


def _video_frame(observation: dict) -> np.ndarray:
    front = observation["front"]
    wrist = cv2.resize(observation["wrist"], (front.shape[0] * 480 // 640, front.shape[0]))
    return cv2.cvtColor(np.hstack([front, wrist]), cv2.COLOR_RGB2BGR)


def run_episode(sim, policy, pre, post, features, layout, target: str, rng, args, video_path) -> str:
    sim.reset(sample_home_pose(rng, HOME_POSE, HOME_JITTER_DEG), layout.as_cube_poses())
    policy.reset()
    start_z = {c: float(sim.cube_position(f"{c}_cube")[2]) for c in COLORS}
    task = canonical_instruction(target)
    device = torch.device(policy.config.device)
    action_names = features[ACTION]["names"]
    writer = None
    try:
        for _ in range(round(args.max_seconds * FPS)):
            observation = sim.observation()
            if video_path is not None:
                frame = _video_frame(observation)
                if writer is None:
                    writer = cv2.VideoWriter(
                        str(video_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        FPS,
                        (frame.shape[1], frame.shape[0]),
                    )
                writer.write(frame)
            obs_frame = build_dataset_frame(features, observation, prefix=OBS_STR)
            values = predict_action(
                obs_frame,
                policy,
                device,
                pre,
                post,
                policy.config.use_amp,
                task=task,
                robot_type="lekiwi_client",
            )
            sim.step(dict(zip(action_names, values.squeeze(0).tolist(), strict=True)))
            lifts = {c: float(sim.cube_position(f"{c}_cube")[2]) - z for c, z in start_z.items()}
            outcome = classify_outcome(lifts, target, MIN_LIFT_M, OTHER_CUBE_MAX_LIFT_M)
            if outcome is not None:
                return outcome
            if sim.viewer_closed:
                raise KeyboardInterrupt
        return "timeout"
    finally:
        if writer is not None:
            writer.release()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s", force=True)
    policy, pre, post = load_policy(args.policy_path)
    features = create_dataset_features()
    rng = np.random.default_rng(args.seed)
    if args.video_dir is not None:
        args.video_dir.mkdir(parents=True, exist_ok=True)

    results: list[tuple[str, str]] = []
    start = time.time()
    with SyncLeKiwiSim(fps=FPS, view=args.view) as sim:
        sim.reset(HOME_POSE, {})
        for layout_idx in range(args.episodes_per_color):
            layout = sample_visible_layout(sim, rng)
            for target in episode_targets(rng):
                video = args.video_dir / f"layout{layout_idx:03d}_{target}.mp4" if args.video_dir else None
                outcome = run_episode(sim, policy, pre, post, features, layout, target, rng, args, video)
                results.append((target, outcome))
                logging.info("layout %d, %-5s -> %s", layout_idx, target, outcome)

    summary = summarize_outcomes(results)
    print(f"\nEvaluated {len(results)} episodes in {time.time() - start:.0f}s ({args.policy_path})")
    for group, counts in summary.items():
        n = max(counts["episodes"], 1)
        print(
            f"  {group:6s} success {counts['success'] / n:6.1%}   wrong cube {counts['wrong_cube'] / n:6.1%}   "
            f"timeout {counts['timeout'] / n:6.1%}   ({counts['episodes']} episodes)"
        )
    if args.output is not None:
        args.output.write_text(json.dumps({"policy": str(args.policy_path), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
