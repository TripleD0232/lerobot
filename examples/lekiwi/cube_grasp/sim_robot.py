"""Real-time variant of Ekumen's LeKiwiMujoco simulation.

Ekumen's `LeKiwiMujoco.run_mujoco_loop` renders both cameras and syncs the viewer after *every*
1 ms physics step, so on a laptop the simulation runs at ~5% of real time and teleop feels laggy.
This subclass keeps their model, kinematics and action/observation bookkeeping, but:
  - advances physics to follow the wall clock (real-time factor ~1),
  - renders the cameras only at `camera_fps`, syncs the viewer only at `viewer_fps`,
  - can run without the viewer window (`headless=True`),
  - widens the jaw to the real SO-101 opening (~100 deg; Ekumen's model stops at 0.6 rad = 34 deg),
  - maps the gripper to lerobot's 0 (closed) .. 100 (open) range, like the real robot,
  - puts the wrist camera (mount, camera, view) on the gripper's left side like our robot
    (Ekumen's model mounts it on the right; see wrist_camera_mirror.py),
  - turns off floor reflections (they show up as fake cube blobs in the front camera).
"""

from __future__ import annotations

import logging
import time
from contextlib import nullcontext

import mujoco
import mujoco.viewer
import numpy as np
from lekiwi_sim.robot import LeKiwiMujoco, LeKiwiMujocoConfig
from wrist_camera_mirror import build_mirrored_wrist_camera_model

GRIPPER_KEY = "arm_gripper.pos"
ARM_ACTUATOR_TO_KEY = {
    "Rotation": "shoulder_pan_joint_pos",
    "Pitch": "shoulder_lift_joint_pos",
    "Elbow": "elbow_flex_joint_pos",
    "Wrist_Pitch": "wrist_flex_joint_pos",
    "Wrist_Roll": "wrist_roll_joint_pos",
    "Jaw": "jaw_joint_pos",
}
WHEEL_ACTUATOR_TO_KEY = {
    "base_back_wheel": "base_back_wheel_vel",
    "base_right_wheel": "base_right_wheel_vel",
    "base_left_wheel": "base_left_wheel_vel",
}
ARM_JOINT_TO_OBS = {
    "Rotation": "arm_shoulder_pan.pos",
    "Pitch": "arm_shoulder_lift.pos",
    "Elbow": "arm_elbow_flex.pos",
    "Wrist_Pitch": "arm_wrist_flex.pos",
    "Wrist_Roll": "arm_wrist_roll.pos",
    "Jaw": GRIPPER_KEY,
}
SO101_JAW_OPEN_RAD = 1.745  # upper gripper limit of TheRobotStudio's SO-101 MJCF (~100 deg)
MAX_STEPS_PER_TICK = 200  # if the PC falls behind, slow the sim down rather than freeze
MAX_LAG_S = 0.1  # if the sim lags the wall clock by more than this, drop the backlog instead of bursting


class RealtimeLeKiwiMujoco(LeKiwiMujoco):
    def __init__(
        self,
        config: LeKiwiMujocoConfig | None = None,
        headless: bool = False,
        camera_fps: float = 30.0,
        viewer_fps: float = 60.0,
        gripper_percent: bool = True,
        jaw_open_rad: float = SO101_JAW_OPEN_RAD,
        wrist_camera_side: str = "left",
    ) -> None:
        config = config or LeKiwiMujocoConfig()
        super().__init__(config)
        if wrist_camera_side not in ("left", "right"):
            raise ValueError(f"wrist_camera_side must be 'left' or 'right', got {wrist_camera_side!r}")
        if wrist_camera_side == "left":
            self.mj_model = build_mirrored_wrist_camera_model(config.scene_path)
            self.mj_model.opt.timestep = config.timestep
            self.mj_data = mujoco.MjData(self.mj_model)
        self.headless = headless
        self.camera_period = 1.0 / camera_fps
        self.viewer_period = 1.0 / viewer_fps
        self.gripper_percent = gripper_percent
        self._set_jaw_limit(jaw_open_rad)
        self.jaw_max_deg = float(np.degrees(self.mj_model.joint("Jaw").range[1]))
        self.mj_model.mat_reflectance[:] = 0.0
        self.real_time_factor = 0.0

    def _set_jaw_limit(self, open_rad: float) -> None:
        """Sets the jaw joint and actuator upper limit (closed stays at 0)."""
        self.mj_model.jnt_range[self.mj_model.joint("Jaw").id] = [0.0, open_rad]
        self.mj_model.actuator_ctrlrange[self.mj_model.actuator("Jaw").id] = [0.0, open_rad]

    # ------------------------------------------------------------ gripper units
    def _gripper_to_sim_deg(self, value: float) -> float:
        return value * self.jaw_max_deg / 100.0 if self.gripper_percent else value

    def _gripper_from_sim_deg(self, value: float) -> float:
        return value * 100.0 / self.jaw_max_deg if self.gripper_percent else value

    def send_action(self, action: dict) -> dict:
        if GRIPPER_KEY in action:
            action = {**action, GRIPPER_KEY: self._gripper_to_sim_deg(float(action[GRIPPER_KEY]))}
        return super().send_action(action)

    # ------------------------------------------------------------ loop pieces
    def _apply_controls(self) -> None:
        action = self.protected_lekiwi_data.get_action_data()
        for actuator, key in {**WHEEL_ACTUATOR_TO_KEY, **ARM_ACTUATOR_TO_KEY}.items():
            self.mj_data.actuator(actuator).ctrl[0] = action[key]

    def _state(self) -> dict[str, float]:
        wheel_qvel = np.array(
            [
                self.mj_data.joint(j).qvel[0]
                for j in ("base_left_wheel_joint", "base_right_wheel_joint", "base_back_wheel_joint")
            ]
        )
        vx, vy, omega = self.mobile_base_kinematics.forward_kinematics(wheel_qvel)
        state = {"x.vel": float(vx), "y.vel": float(vy), "theta.vel": float(np.degrees(omega))}
        for joint, key in ARM_JOINT_TO_OBS.items():
            state[key] = float(np.degrees(self.mj_data.joint(joint).qpos[0]))
        state[GRIPPER_KEY] = self._gripper_from_sim_deg(state[GRIPPER_KEY])
        return state

    def _render_cameras(self, renderers: dict[str, mujoco.Renderer]) -> dict[str, np.ndarray]:
        frames = {}
        for cam, renderer in renderers.items():
            renderer.update_scene(self.mj_data, camera=cam)
            frames[cam] = renderer.render()
        return frames

    def _step_to_wall_clock(self, wall_start: float, sim_start: float) -> None:
        target = sim_start + (time.perf_counter() - wall_start)
        steps = 0
        while self.mj_data.time < target and steps < MAX_STEPS_PER_TICK:
            self._apply_controls()
            mujoco.mj_step(self.mj_model, self.mj_data)
            steps += 1

    def run_mujoco_loop(self) -> None:
        renderers = {
            "front": mujoco.Renderer(self.mj_model, width=640, height=480),
            "wrist": mujoco.Renderer(self.mj_model, width=480, height=640),
        }
        viewer_ctx = (
            nullcontext(None) if self.headless else mujoco.viewer.launch_passive(self.mj_model, self.mj_data)
        )
        try:
            with viewer_ctx as viewer:
                self._loop(renderers, viewer)
        finally:
            for renderer in renderers.values():
                renderer.close()
            self.mujoco_is_running = False

    def _loop(self, renderers: dict[str, mujoco.Renderer], viewer) -> None:
        wall_start, sim_start = time.perf_counter(), self.mj_data.time
        log_wall, log_sim = wall_start, sim_start
        last_render = last_sync = -1.0
        while self.mujoco_is_running and (viewer is None or viewer.is_running()):
            self._step_to_wall_clock(wall_start, sim_start)
            now = time.perf_counter()
            if sim_start + (now - wall_start) - self.mj_data.time > MAX_LAG_S:
                wall_start, sim_start = now, self.mj_data.time
                logging.debug("sim fell behind the wall clock; dropping backlog")
            if now - last_render >= self.camera_period:
                self.protected_observation.set_observation(
                    {**self._state(), **self._render_cameras(renderers)}
                )
                last_render = now
            if viewer is not None and now - last_sync >= self.viewer_period:
                viewer.sync()
                last_sync = now
            if now - log_wall >= 5.0:
                self.real_time_factor = (self.mj_data.time - log_sim) / (now - log_wall)
                logging.info("sim real-time factor: %.2f", self.real_time_factor)
                log_wall, log_sim = now, self.mj_data.time
            time.sleep(0.0005)
