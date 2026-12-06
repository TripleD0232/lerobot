"""Run a LeRobot policy trained on the real ParaFlex set (default jjjff/smolvla_paraflex_unfrozen) in the MuJoCo port.

Three modes, from the cheapest check to the closed loop:

  # 1. real frames -> policy: predicted action chunks against the recorded actions (no sim; checks the pipeline)
  python examples/lekiwi/paraflex_sim/eval_smolvla.py --offline 6
  # 2. recorded actions -> sim: sim state against the recorded state (no policy; checks actuators and servo model)
  python examples/lekiwi/paraflex_sim/eval_smolvla.py --replay 6
  # 3. closed loop in the sim, per task
  python examples/lekiwi/paraflex_sim/eval_smolvla.py --episodes 5 --tasks cube screw tool --video-dir outputs/paraflex_eval
  # watching it: --view (MuJoCo window, front | wrist insets at the bottom), --display (Rerun, as --display_data on
  # the real robot; on WSL start `rerun --web-viewer` in another terminal and open http://localhost:9090)
  python examples/lekiwi/paraflex_sim/eval_smolvla.py --episodes 1 --tasks cube --view --display

The policy sees what the real robot recorded: 9-D state in dataset units (offset set C on the arm), front and wrist
frames 480 x 640 after a JPEG round trip, the task string of the set. Its preprocessor renames front/wrist to
camera1/camera2 (the rename map it was trained with).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paraflex_config import STATE_NAMES, dataset_to_sim_deg, gripper_pct_to_opening  # noqa: E402
from paraflex_env import ParaFlexLeKiwiSim  # noqa: E402

from lerobot.configs.policies import PreTrainedConfig  # noqa: E402
from lerobot.policies.factory import get_policy_class, make_pre_post_processors  # noqa: E402
from lerobot.policies.utils import prepare_observation_for_inference  # noqa: E402
from lerobot.utils.rerun_visualization import init_rerun, log_rerun_data  # noqa: E402

DATASET, REVISION = "jjjff/paraflex-seperate", "c2c56b9b68c50698d92c51e2564da1fa0cd8d6bd"
FPS = 30
# task string of the real set -> configs of the Isaac project (targets chosen per episode in turn)
TASKS = {
    "cube": ("Grab the cube", ["real_grab_cube.yaml"]),
    "screw": ("Grab the screw", ["real_grab_screw_m3x6.yaml", "real_grab_screw_m3x10.yaml"]),
    "tool": ("Pick up the tool", ["real_pick_tool_phillips.yaml", "real_pick_tool_slotted.yaml"]),
}


def load_policy(path: str):
    if not Path(path).exists():
        from huggingface_hub import snapshot_download  # noqa: PLC0415

        path = snapshot_download(path)
    config = PreTrainedConfig.from_pretrained(path)
    policy = get_policy_class(config.type).from_pretrained(path)
    policy.eval()
    pre, post = make_pre_post_processors(policy_cfg=config, pretrained_path=str(path))
    return policy, pre, post


def to_policy_obs(state: np.ndarray, front: np.ndarray, wrist: np.ndarray) -> dict:
    return {
        "observation.state": np.asarray(state, dtype=np.float32),
        "observation.images.front": front,
        "observation.images.wrist": wrist,
    }


@torch.inference_mode()
def infer_chunk(policy, pre, post, obs: dict, task: str) -> np.ndarray:
    """(chunk, 9) actions in dataset units for one observation."""
    device = torch.device(policy.config.device)
    batch = pre(prepare_observation_for_inference(dict(obs), device, task, "lekiwi_client"))
    chunk = policy.predict_action_chunk(batch)
    return post(chunk).squeeze(0).float().cpu().numpy()


# ------------------------------------------------------------------------------------------------ 1. offline
def real_episodes(n: int, seed: int):
    from lerobot.datasets import LeRobotDataset  # noqa: PLC0415

    ds = LeRobotDataset(DATASET, revision=REVISION)
    rng = np.random.default_rng(seed)
    eps = rng.choice(ds.num_episodes, size=min(n, ds.num_episodes), replace=False)
    return ds, sorted(int(e) for e in eps)


def frame_np(item) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    img = {
        c: (item[f"observation.images.{c}"].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        for c in ("front", "wrist")
    }
    return item["observation.state"].numpy(), img["front"], img["wrist"], item["action"].numpy()


def offline(args, policy, pre, post) -> dict:
    ds, eps = real_episodes(args.offline, args.seed)
    errs, holds = [], []
    for ep in eps:
        e = ds.meta.episodes[ep]
        lo, n = e["dataset_from_index"], e["length"]
        task = e["tasks"][0]
        actions = np.stack([ds.hf_dataset[lo + i]["action"] for i in range(n)])
        for t in range(0, n - 10, args.offline_stride):
            s, fr, wr, _ = frame_np(ds[lo + t])
            chunk = infer_chunk(policy, pre, post, to_policy_obs(s, fr, wr), task)
            k = min(len(chunk), n - t, args.horizon)
            errs.append(np.abs(chunk[:k, :6] - actions[t : t + k, :6]).mean(0))
            holds.append(
                np.abs(s[None, :6] - actions[t : t + k, :6]).mean(0)
            )  # baseline: hold the current state
        logging.info("offline: episode %d (%s) done", ep, task)
    errs, holds = np.array(errs), np.array(holds)
    names = [n.split(".")[0].replace("arm_", "") for n in STATE_NAMES[:6]]
    out = {
        "episodes": eps,
        "chunks": len(errs),
        "horizon": args.horizon,
        "policy_mae": dict(zip(names, np.round(errs.mean(0), 2).tolist(), strict=True)),
        "hold_state_mae": dict(zip(names, np.round(holds.mean(0), 2).tolist(), strict=True)),
    }
    print(json.dumps(out, indent=1))
    return out


# ------------------------------------------------------------------------------------------------ 2. replay
def replay(args) -> dict:
    ds, eps = real_episodes(args.replay, args.seed)
    rows = []
    for dead, arm_delay in ((d, a) for d in args.servo_dead_s for a in args.arm_delay_frames):
        with ParaFlexLeKiwiSim(
            "real_grab_cube.yaml", cameras=(), servo_dead_s=dead, arm_delay_frames=arm_delay
        ) as sim:
            arm_err, grip_err = [], []
            for ep in eps:
                e = ds.meta.episodes[ep]
                lo, n = e["dataset_from_index"], e["length"]
                st = np.stack([ds.hf_dataset[lo + i]["observation.state"] for i in range(n)])
                ac = np.stack([ds.hf_dataset[lo + i]["action"] for i in range(n)])
                sim.reset(
                    seed=0, layout={sim.target_id: (1.0, 1.0, 0.0)}
                )  # target far away: no object in the gripper
                q0 = np.radians(dataset_to_sim_deg(st[0, :5], sim.offset_set))
                sim.data.qpos[sim._arm_qadr] = q0
                sim.data.ctrl[sim._arm_act] = q0
                op = float(gripper_pct_to_opening(st[0, 5]))
                sim.data.qpos[[sim._jaw_qadr, sim._jaw_r_qadr]] = op
                sim.clear_command_history()
                sim.last_action = {}
                i_close = int(np.argmax(ac[:, 5])) + int(
                    np.argmax(ac[np.argmax(ac[:, 5]) :, 5] < ac[:, 5].max() / 2)
                )
                for i in range(n - 1):
                    sim.step(dict(zip(STATE_NAMES, ac[i].tolist(), strict=True)), render=False)
                    s = sim.state_vector()
                    arm_err.append(np.abs(s[:5] - st[i + 1, :5]))
                    if (
                        i + 1 < i_close
                    ):  # before the close: afterwards the real jaws hold an object, the sim ones do not
                        grip_err.append(abs(s[5] - st[i + 1, 5]))
            rows.append(
                {
                    "servo_dead_s": dead,
                    "arm_delay_frames": arm_delay,
                    "arm_mae_deg": np.round(np.mean(arm_err, 0), 2).tolist(),
                    "arm_p95_deg": np.round(np.percentile(arm_err, 95, axis=0), 2).tolist(),
                    "gripper_rmse_before_close_pct": round(float(np.sqrt(np.mean(np.square(grip_err)))), 2),
                }
            )
            print(json.dumps(rows[-1]))
    return {"episodes": eps, "results": rows}


# ------------------------------------------------------------------------------------------------ 3. closed loop
def video_frame(obs: dict, status: dict, t: float) -> np.ndarray:
    img = np.hstack([obs["front"], obs["wrist"]])
    txt = f"t={t:4.1f}s lift={status['lift_m'] * 100:4.1f}cm tcp={status['tcp_dist_m'] * 100:4.1f}cm grip={obs['arm_gripper.pos']:5.1f}%"
    cv2.putText(img, txt, (10, 470), 0, 0.6, (255, 255, 0), 2)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def visible_layout(sim: ParaFlexLeKiwiSim, min_px: int, tries: int = 100) -> dict | None:
    """A sampled target pose that shows at least min_px pixels in the wrist or the front camera at the reset (the
    rendered rule of the Isaac configs, seen_at_reset); None if no try passes (the episode is skipped)."""
    for _ in range(tries):
        layout = {sim.target_id: sim.sample_target_pose()}
        sim.reset(layout=layout, settle_s=0.2)
        if max(sim.visible_px(sim.target_id, c) for c in ("front", "wrist")) >= min_px:
            return layout
    return None


def closed_loop(args, policy, pre, post) -> dict:
    results = []
    rng = np.random.default_rng(args.seed)
    if args.display:
        # Rerun's native viewer cannot start on WSL's GPU driver (no R32Float render target): run its web viewer
        # (`rerun --web-viewer`, then open http://localhost:9090 in a Windows browser) and connect to it
        init_rerun("paraflex_sim_rollout", ip=args.rerun_ip, port=args.rerun_port)
    for key in args.tasks:
        task, configs = TASKS[key]
        for ep in range(args.episodes):
            config = configs[ep % len(configs)]
            ep_seed = int(rng.integers(1 << 31))
            with ParaFlexLeKiwiSim(config, wrist_fovy_deg=args.wrist_fovy, view=args.view) as sim:
                sim.rng = np.random.default_rng(ep_seed)
                tcfg = sim.cfg["objects"][sim.target_id]["random"]
                min_px = (tcfg.get("seen_at_reset") or {}).get("min_px", 200)
                layout = visible_layout(sim, min_px)
                if layout is None:
                    logging.warning(
                        "%s episode %d: no target pose visible at the reset in 100 tries, skipped", key, ep
                    )
                    results.append(
                        {
                            "task": key,
                            "config": config,
                            "episode": ep,
                            "seed": ep_seed,
                            "outcome": "no_layout",
                            "lift_success": False,
                        }
                    )
                    continue
                obs = sim.reset(layout=layout)
                policy.reset()
                writer, queue, t0 = None, [], time.time()
                best = {"lift_m": -1.0}
                min_tcp, min_cmd_z, close_cmd_z, prev_grip = np.inf, np.inf, None, obs["arm_gripper.pos"]
                outcome = "timeout"
                for step in range(round(args.max_seconds * FPS)):
                    if not queue:
                        chunk = infer_chunk(
                            policy,
                            pre,
                            post,
                            to_policy_obs(
                                np.array([obs[k] for k in STATE_NAMES], dtype=np.float32),
                                obs["front"],
                                obs["wrist"],
                            ),
                            task,
                        )
                        queue = list(chunk[: args.n_action_steps])
                    action = queue.pop(0)
                    act = dict(zip(STATE_NAMES, action.tolist(), strict=True))
                    cmd_z = float(sim.command_gripper_point(act)[2])
                    min_cmd_z = min(min_cmd_z, cmd_z)
                    if (
                        close_cmd_z is None and prev_grip > 50.0 >= act["arm_gripper.pos"]
                    ):  # the first close command
                        close_cmd_z = cmd_z
                    prev_grip = act["arm_gripper.pos"]
                    obs = sim.step(act)
                    if args.view:  # the policy cameras as insets in the MuJoCo window
                        sim.show_in_viewer({"front": obs["front"], "wrist": obs["wrist"]})
                        if not sim.viewer.is_running():
                            raise KeyboardInterrupt
                    if args.display:  # as lerobot-rollout --display_data: cameras, state and action in Rerun
                        log_rerun_data(observation=obs, action=act)
                    status = sim.task_status()
                    min_tcp = min(min_tcp, status["tcp_dist_m"])
                    if status["lift_m"] > best["lift_m"]:
                        best = status
                    if args.video_dir is not None:
                        if writer is None:
                            args.video_dir.mkdir(parents=True, exist_ok=True)
                            path = args.video_dir / f"{key}_{ep:02d}_{Path(config).stem}.mp4"
                            writer = cv2.VideoWriter(
                                str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (1280, 480)
                            )
                        writer.write(video_frame(obs, status, step / FPS))
                    if status["success"]:
                        outcome = "success"
                        break
                if writer is not None:
                    writer.release()
                st = sim.task_status()
                r = {
                    "task": key,
                    "config": config,
                    "episode": ep,
                    "seed": ep_seed,
                    "outcome": outcome,
                    "lift_success": bool(st["lift_success"]),
                    "steps": step + 1,
                    "target_xy_yaw": [round(float(v), 3) for v in layout[sim.target_id]],
                    "colour": sim.object_colors.get("orange_cube"),
                    "max_lift_cm": round(best["lift_m"] * 100, 2),
                    "min_tcp_dist_cm": round(min_tcp * 100, 2),
                    "min_cmd_gripper_point_z_cm": round(min_cmd_z * 100, 2),
                    "cmd_gripper_point_z_at_first_close_cm": None
                    if close_cmd_z is None
                    else round(close_cmd_z * 100, 2),
                    "wall_s": round(time.time() - t0, 1),
                }
                results.append(r)
                logging.info("%s", r)
    summary = {
        k: {
            "isaac_judge": f"{sum(r['outcome'] == 'success' for r in results if r['task'] == k)}/"
            f"{sum(r['task'] == k for r in results)}",
            "lifted_and_held": f"{sum(r['lift_success'] for r in results if r['task'] == k)}/"
            f"{sum(r['task'] == k for r in results)}",
        }
        for k in args.tasks
    }
    print("success:", json.dumps(summary))
    return {"summary": summary, "episodes": results}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--policy", default="jjjff/smolvla_paraflex_unfrozen", help="Hub id or local pretrained_model dir."
    )
    ap.add_argument("--offline", type=int, default=0, help="Real episodes for the offline check.")
    ap.add_argument("--offline-stride", type=int, default=25)
    ap.add_argument("--horizon", type=int, default=50, help="Chunk steps compared in the offline check.")
    ap.add_argument("--replay", type=int, default=0, help="Real episodes for the replay check.")
    ap.add_argument(
        "--servo-dead-s", type=float, nargs="+", default=[0.0], help="Replay: gripper dead times to try."
    )
    ap.add_argument(
        "--arm-delay-frames", type=int, nargs="+", default=[5], help="Replay: arm command delays to try."
    )
    ap.add_argument("--episodes", type=int, default=0, help="Closed-loop episodes per task.")
    ap.add_argument("--tasks", nargs="+", default=["cube", "screw", "tool"], choices=list(TASKS))
    ap.add_argument("--n-action-steps", type=int, default=50, help="Actions executed per chunk (model: 50).")
    ap.add_argument("--max-seconds", type=float, default=15.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video-dir", type=Path)
    ap.add_argument(
        "--wrist-fovy", type=float, help="Override the wrist camera vertical FOV (deg; Isaac: 70)."
    )
    ap.add_argument(
        "--view",
        action="store_true",
        help="Closed loop: MuJoCo viewer with the front and wrist images as insets.",
    )
    ap.add_argument(
        "--display",
        action="store_true",
        help="Closed loop: stream cameras, state and action to Rerun (start `rerun --web-viewer` first).",
    )
    ap.add_argument("--rerun-ip", default="127.0.0.1")
    ap.add_argument("--rerun-port", type=int, default=9876)
    ap.add_argument("--output", type=Path, help="Write the results JSON here.")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", force=True)
    out = {}
    if args.replay:
        out["replay"] = replay(args)
    if args.offline or args.episodes:
        policy, pre, post = load_policy(args.policy)
        if args.offline:
            out["offline"] = offline(args, policy, pre, post)
        if args.episodes:
            out["closed_loop"] = closed_loop(args, policy, pre, post)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
