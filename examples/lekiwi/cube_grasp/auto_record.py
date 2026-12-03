"""Records the multi-color "grab the <color> cube" LeRobotDataset in the MuJoCo sim with a scripted policy.

Task (see task_spec.py): red, green and blue cubes lie in front of LeKiwi, all visible in the front
camera; the instruction names one color and the arm picks that cube up. Every random layout is
recorded once per color, so the same scene appears with each instruction. IK plans a top-down grasp,
the scripted policy streams 30 FPS actions with smooth noise on the *executed* commands (the dataset
stores the clean ones, DART-style), and an episode is kept only if the named cube, and no other, was
lifted.

The features match record_grab_cube.py (LeKiwiClient schema: 9-D action/state, front 480x640 and wrist
640x480 cameras) plus the instruction as the frame's `task`, which language-conditioned policies
(multi_task_dit, SmolVLA, ...) read. The simulator runs in-process: no sim_host.py, no ports.

    python examples/lekiwi/cube_grasp/auto_record.py --num-episodes 300
    python examples/lekiwi/cube_grasp/auto_record.py --num-episodes 6 --view        # watch it
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
from scripted_policy import (
    ARM_KEYS,
    HOME_POSE,
    GraspPoses,
    grasp_plan,
    plan_actions,
    sample_home_pose,
)
from sim_ik import GraspIK
from sim_scene import CAMERA_SHAPES, SyncLeKiwiSim
from task_spec import (
    COLORS,
    SceneLayout,
    boxes_overlap,
    classify_outcome,
    episode_targets,
    perturb_actions,
    sample_instruction,
    sample_layout,
    sample_time_scales,
    smooth_noise,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lekiwi_setup import CAMERAS, ROBOT_ID, SIM_IP  # noqa: E402

from lerobot.datasets import LeRobotDataset  # noqa: E402
from lerobot.robots.lekiwi import LeKiwiClient, LeKiwiClientConfig  # noqa: E402
from lerobot.utils.constants import ACTION, OBS_STR  # noqa: E402
from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features  # noqa: E402

FPS = 30
DEFAULT_REPO_ID = "rll/lekiwi_grab_color_cube_scripted"
ROBOT_TYPE = "lekiwi_client"  # LeKiwiClient.name, as in the teleop recordings
GRIPPER_OPEN = 50.0  # % : ~50 deg, wide enough for the 32 mm cube without sweeping the neighbours
GRIPPER_CLOSED = 0.0
HOME_JITTER_DEG = 4.0
# TCP heights above the cube center (m)
HOVER_DZ, PRE_GRASP_DZ, GRASP_DZ, LIFT_DZ = 0.10, 0.04, 0.003, 0.12
IK_SEED_DEG = np.array([0.0, 40.0, 30.0, 20.0, 0.0])
MIN_LIFT_M = 0.04
OTHER_CUBE_MAX_LIFT_M = 0.02  # lifting a wrong cube fails the episode
NOISE_TAU_S = 0.5
TIME_SCALE_RANGE = (0.8, 1.25)
IMAGE_MARGIN_PX = 20  # cubes must sit fully inside the front image, this far from the border
OCCLUSION_MARGIN_PX = 6  # and must not overlap each other in it
MAX_VISIBLE_LAYOUT_TRIES = 200
# Encode the videos while recording (no PNG round trip). The sim waits for the encoder instead of
# dropping frames: it is not a real-time camera, so every frame must match its action.
ENCODING = {"streaming_encoding": True, "encoder_drop_on_full": False}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--num-episodes", type=int, default=300, help="Successful episodes to record.")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--root", type=Path, default=None, help="Dataset folder (default: HF cache).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--noise-deg", type=float, default=2.0, help="Executed-action noise std (0: off).")
    parser.add_argument("--view", action="store_true", help="Open the MuJoCo viewer while recording.")
    parser.add_argument("--display", action="store_true", help="Stream the cameras/actions to Rerun.")
    parser.add_argument("--resume", action="store_true", help="Append to an existing dataset.")
    parser.add_argument("--push", action="store_true", help="Upload to the Hugging Face Hub at the end.")
    return parser.parse_args()


# ------------------------------------------------------------------ scene
def _inside_image(box: tuple[float, float, float, float] | None, camera: str) -> bool:
    height, width = CAMERA_SHAPES[camera]
    return box is not None and (
        box[0] >= IMAGE_MARGIN_PX
        and box[1] >= IMAGE_MARGIN_PX
        and box[2] <= width - IMAGE_MARGIN_PX
        and box[3] <= height - IMAGE_MARGIN_PX
    )


def layout_fully_visible(sim: SyncLeKiwiSim, layout: SceneLayout) -> bool:
    """Every cube inside the front image and none hiding another (the camera sits almost at floor level)."""
    boxes = [sim.cube_box_in_camera(x, y, yaw) for _, x, y, yaw in layout.cubes]
    if not all(_inside_image(box, "front") for box in boxes):
        return False
    return not any(boxes_overlap(a, b, OCCLUSION_MARGIN_PX) for a, b in combinations(boxes, 2))


def sample_visible_layout(sim: SyncLeKiwiSim, rng: np.random.Generator) -> SceneLayout:
    def in_view(x: float, y: float) -> bool:
        return _inside_image(sim.cube_box_in_camera(x, y, 0.0), "front")

    for _ in range(MAX_VISIBLE_LAYOUT_TRIES):
        layout = sample_layout(rng, in_view)
        if layout_fully_visible(sim, layout):
            return layout
    raise RuntimeError("No layout with all cubes visible in the front camera; check the camera setup")


def plan_grasp(sim: SyncLeKiwiSim, ik: GraspIK, color: str, yaw: float) -> GraspPoses | None:
    """IK for hover / pre-grasp / grasp / lift above the cube; None if any pose is unreachable."""
    center = sim.cube_position(f"{color}_cube")
    qpos = sim.data.qpos.copy()
    seed, poses = IK_SEED_DEG, {}
    for name, dz in (
        ("hover", HOVER_DZ),
        ("pre_grasp", PRE_GRASP_DZ),
        ("grasp", GRASP_DZ),
        ("lift", LIFT_DZ),
    ):
        result = ik.solve(qpos, center + np.array([0.0, 0.0, dz]), yaw, seed)
        if not result.ok:
            logging.warning(
                "IK failed for %s (%.1f mm, %.1f deg)",
                name,
                result.position_error_m * 1e3,
                result.angle_error_deg,
            )
            return None
        poses[name] = dict(zip(ARM_KEYS, result.joints_deg, strict=True))
        seed = np.array(result.joints_deg)
    return GraspPoses(**poses)


# ------------------------------------------------------------------ dataset
def create_dataset_features() -> dict[str, dict]:
    """The schema the teleop recordings get from a LeKiwiClient (it is not connected here)."""
    client = LeKiwiClient(LeKiwiClientConfig(remote_ip=SIM_IP, id=ROBOT_ID, cameras=CAMERAS))
    return {
        **hw_to_dataset_features(client.action_features, ACTION),
        **hw_to_dataset_features(client.observation_features, OBS_STR),
    }


def create_dataset(repo_id: str, root: Path | None, resume: bool) -> LeRobotDataset:
    if resume:
        return LeRobotDataset.resume(repo_id, root=root, **ENCODING)
    return LeRobotDataset.create(
        repo_id=repo_id,
        root=root,
        fps=FPS,
        features=create_dataset_features(),
        robot_type=ROBOT_TYPE,
        use_videos=True,
        **ENCODING,
    )


def record_episode(sim, dataset, recorded, executed, task: str, display: bool) -> None:
    """Observation, then the clean scripted action as the label, while the robot gets the noisy one."""
    for label, command in zip(recorded, executed, strict=True):
        observation = sim.observation()
        dataset.add_frame(
            {
                **build_dataset_frame(dataset.features, observation, prefix=OBS_STR),
                **build_dataset_frame(dataset.features, label, prefix=ACTION),
                "task": task,
            }
        )
        if display:
            from lerobot.utils.rerun_visualization import log_rerun_data

            log_rerun_data(observation=observation, action=label)
        sim.step(command)
        if sim.viewer_closed:
            raise KeyboardInterrupt


def grasp_succeeded(sim: SyncLeKiwiSim, target: str, start_z: dict[str, float]) -> bool:
    lifts = {c: float(sim.cube_position(f"{c}_cube")[2]) - z for c, z in start_z.items()}
    return classify_outcome(lifts, target, MIN_LIFT_M, OTHER_CUBE_MAX_LIFT_M) == "success"


def run_episode(sim, ik, dataset, rng, layout: SceneLayout, target: str, args) -> bool:
    home = sample_home_pose(rng, HOME_POSE, HOME_JITTER_DEG)
    sim.reset(home, layout.as_cube_poses())
    poses = plan_grasp(sim, ik, target, layout.pose(target)[2])
    if poses is None:
        return False
    start_z = {c: float(sim.cube_position(f"{c}_cube")[2]) for c in COLORS}
    scales = sample_time_scales(
        rng, len(grasp_plan(home, poses, GRIPPER_OPEN, GRIPPER_CLOSED)), *TIME_SCALE_RANGE
    )
    clean = plan_actions(home, poses, GRIPPER_OPEN, GRIPPER_CLOSED, FPS, time_scales=scales)
    noise = smooth_noise(rng, len(clean), len(ARM_KEYS), args.noise_deg, NOISE_TAU_S * FPS)
    executed = perturb_actions(clean, noise, ARM_KEYS)
    task = sample_instruction(target, rng)
    record_episode(sim, dataset, clean, executed, task, args.display)

    success = grasp_succeeded(sim, target, start_z)
    logging.info(
        "%-24s at (%.3f, %.3f): %s", repr(task), *layout.pose(target)[:2], "kept" if success else "discarded"
    )
    if success:
        dataset.save_episode()
    else:
        dataset.clear_episode_buffer()
    return success


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s", force=True)
    rng = np.random.default_rng(args.seed)
    dataset = create_dataset(args.repo_id, args.root, args.resume)
    if args.display:
        from lerobot.utils.rerun_visualization import init_rerun

        init_rerun(session_name="lekiwi_auto_record")

    kept = dict.fromkeys(COLORS, 0)
    attempts = 0
    start = time.time()
    try:
        with SyncLeKiwiSim(fps=FPS, view=args.view) as sim:
            ik = GraspIK(sim.model)
            sim.reset(HOME_POSE, {})  # settle the base so the front camera pose is the recording one
            while sum(kept.values()) < args.num_episodes:
                layout = sample_visible_layout(sim, rng)
                for target in episode_targets(rng):
                    if sum(kept.values()) >= args.num_episodes:
                        break
                    attempts += 1
                    kept[target] += run_episode(sim, ik, dataset, rng, layout, target, args)
                logging.info(
                    "kept %d/%d %s (%d attempts, %.0fs)",
                    sum(kept.values()),
                    args.num_episodes,
                    kept,
                    attempts,
                    time.time() - start,
                )
    except KeyboardInterrupt:
        logging.info("Stopped; keeping the finished episodes")
        if dataset.has_pending_frames():
            dataset.clear_episode_buffer()
    finally:
        dataset.finalize()
        print(f"Saved {sum(kept.values())} episodes {kept} ({attempts} attempts) to {dataset.root}")
        if args.push and sum(kept.values()) > 0:
            dataset.push_to_hub()


if __name__ == "__main__":
    main()
