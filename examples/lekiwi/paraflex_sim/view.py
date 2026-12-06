"""Open the LeKiwi + ParaFlex MuJoCo scene in the viewer (WSLg / X11 window).

    python examples/lekiwi/paraflex_sim/view.py                                  # Grab the cube scene, robot at rest
    python examples/lekiwi/paraflex_sim/view.py --config real_pick_tool_phillips.yaml --seed 3
    python examples/lekiwi/paraflex_sim/view.py --base 0.05 0 15                 # drive: forward m/s, left m/s, deg/s
    python examples/lekiwi/paraflex_sim/view.py --save-cameras /tmp/cams.png     # also write the policy cameras once

The sim runs in real time and holds the arm at its start pose; close the window (or Ctrl+C) to quit. In the viewer:
double-click a body to select it, Ctrl + right-drag to push it, Tab / Shift+Tab hide the side panels, S toggles
shadows (off by default here: they halve the frame rate under WSL), R reflections.
"""

from __future__ import annotations

import argparse
import time

import cv2
import mujoco
import numpy as np
from paraflex_env import ParaFlexLeKiwiSim


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--config", default="real_grab_cube.yaml", help="A task config in configs/ (real_*.yaml)."
    )
    ap.add_argument("--seed", type=int, default=0, help="Seed of the target pose and the cube colour.")
    ap.add_argument(
        "--base",
        type=float,
        nargs=3,
        default=(0.0, 0.0, 0.0),
        metavar=("X_VEL", "Y_VEL", "THETA_VEL"),
        help="Base velocity command: forward m/s, left m/s, counter-clockwise deg/s.",
    )
    ap.add_argument("--save-cameras", help="Write the front | wrist images after the reset to this PNG.")
    ap.add_argument(
        "--shadows",
        action="store_true",
        help="Draw shadows in the viewer (about half the frame rate; key S toggles them in the window).",
    )
    args = ap.parse_args()

    cams = ("front", "wrist") if args.save_cameras else ()
    with ParaFlexLeKiwiSim(args.config, cameras=cams, view=True) as sim:
        if (
            "arena" in sim.cfg["background"]
        ):  # closed arena: objects along the walls, robot in the middle (arena.py)
            from arena import sample_arena_layout  # noqa: PLC0415

            lay = sample_arena_layout(sim, np.random.default_rng(args.seed))
            obs = sim.reset(layout=lay["objects"], robot_pose=lay["robot"])
        else:
            obs = sim.reset(seed=args.seed)
        # the viewer only: drawing shadows redraws the whole scene (~600k triangles) a second time per frame.
        # The policy cameras (sim.render / observation) keep their shadows.
        sim.viewer.user_scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = int(args.shadows)
        sim.viewer.sync()
        if sim.target_id:
            print(
                f"{args.config}: task {sim.instruction!r}, target {sim.target_id} at "
                f"{np.round(sim.object_pose(sim.target_id)[0][:2], 3).tolist()}"
            )
        else:  # a scene config without a task (scene_final.yaml, scene_real.yaml)
            print(f"{args.config}: scene only, objects {sim._object_ids()}")
        if args.save_cameras:
            cv2.imwrite(
                args.save_cameras, cv2.cvtColor(np.hstack([obs["front"], obs["wrist"]]), cv2.COLOR_RGB2BGR)
            )
            print(f"wrote {args.save_cameras}")
        cmd = dict(zip(("x.vel", "y.vel", "theta.vel"), args.base, strict=True))
        period = 1.0 / sim.fps
        try:
            while sim.viewer.is_running():
                t = time.perf_counter()
                sim.step(cmd, render=False)
                time.sleep(max(0.0, period - (time.perf_counter() - t)))
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
