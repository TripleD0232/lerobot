"""Drives the Ekumen LeKiwi sim synchronously (no ZMQ, no wall clock), for scripted data collection.

One `step(action)` advances physics by exactly one control period, so recording runs as fast as the PC
allows and every frame matches its action. Observations look like LeKiwiClient's: arm/base state plus
"front"/"wrist" RGB frames that went through the same JPEG round trip as the real host's stream.
The cube poses are read straight from the simulator (privileged state, used for planning and scoring).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import nullcontext

import cv2
import mujoco
import mujoco.viewer
import numpy as np
from sim_robot import RealtimeLeKiwiMujoco
from task_spec import project_point

CUBES = ("red_cube", "green_cube", "blue_cube")
CUBE_HALF_SIZE = 0.016
CAMERA_SHAPES = {"front": (480, 640), "wrist": (640, 480)}  # (height, width), as the real cameras
JPEG_QUALITY = 90  # sim_host / lekiwi_host stream quality
PARK_POSITION = (0.0, 2.0)  # where unused cubes go: far out of reach and out of view


def yaw_quat(yaw: float) -> np.ndarray:
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def jpeg_roundtrip(rgb: np.ndarray, quality: int = JPEG_QUALITY) -> np.ndarray:
    ok, buf = cv2.imencode(
        ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    )
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


class SyncLeKiwiSim:
    def __init__(self, fps: int, view: bool = False, grippy: bool = True) -> None:
        self.robot = RealtimeLeKiwiMujoco(headless=True)
        self.model, self.data = self.robot.mj_model, self.robot.mj_data
        if grippy:  # the arm's MJCF asks for these, but they are dropped when it is attached to the base
            self.model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
            self.model.opt.impratio = 10.0
        self.fps = fps
        self.substeps = max(1, round(1.0 / (fps * self.model.opt.timestep)))
        self.renderers = {
            cam: mujoco.Renderer(self.model, height=h, width=w) for cam, (h, w) in CAMERA_SHAPES.items()
        }
        self._viewer_ctx = mujoco.viewer.launch_passive(self.model, self.data) if view else nullcontext(None)
        self.viewer = self._viewer_ctx.__enter__()

    # ------------------------------------------------------------ lifecycle
    def close(self) -> None:
        self._viewer_ctx.__exit__(None, None, None)
        for renderer in self.renderers.values():
            renderer.close()

    def __enter__(self) -> SyncLeKiwiSim:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @property
    def viewer_closed(self) -> bool:
        return self.viewer is not None and not self.viewer.is_running()

    # ------------------------------------------------------------ scene
    def set_cube_pose(self, cube: str, x: float, y: float, yaw: float) -> None:
        adr = self.model.jnt_qposadr[self.model.body(cube).jntadr[0]]
        floor_z = self.data.geom("floor").xpos[2]
        self.data.qpos[adr : adr + 3] = [x, y, floor_z + CUBE_HALF_SIZE]
        self.data.qpos[adr + 3 : adr + 7] = yaw_quat(yaw)
        dof = self.model.body(cube).dofadr[0]
        self.data.qvel[dof : dof + 6] = 0.0

    def reset(
        self,
        home: Mapping[str, float],
        cube_poses: Mapping[str, tuple[float, float, float]],
        settle_s: float = 1.5,
    ) -> None:
        """Fresh sim: robot settles at `home`, then the listed cubes are placed; the rest are parked."""
        mujoco.mj_resetData(self.model, self.data)
        for i, cube in enumerate(CUBES):
            self.set_cube_pose(cube, PARK_POSITION[0] + 0.1 * i, PARK_POSITION[1], 0.0)
        mujoco.mj_forward(self.model, self.data)
        self.hold(home, settle_s)
        for cube, (x, y, yaw) in cube_poses.items():
            self.set_cube_pose(cube, x, y, yaw)
        mujoco.mj_forward(self.model, self.data)
        self.hold(home, 0.3)

    # ------------------------------------------------------------ stepping
    def step(self, action: Mapping[str, float]) -> None:
        self.robot.send_action(dict(action))
        for _ in range(self.substeps):
            self.robot._apply_controls()
            mujoco.mj_step(self.model, self.data)
        if self.viewer is not None:
            self.viewer.sync()

    def hold(self, action: Mapping[str, float], seconds: float) -> None:
        for _ in range(max(1, round(seconds * self.fps))):
            self.step(action)

    def run(self, actions: Sequence[Mapping[str, float]]) -> None:
        for action in actions:
            self.step(action)

    # ------------------------------------------------------------ observation
    def observation(self) -> dict:
        frames = {cam: jpeg_roundtrip(img) for cam, img in self.robot._render_cameras(self.renderers).items()}
        return {**self.robot._state(), **frames}

    def cube_position(self, cube: str) -> np.ndarray:
        return self.data.body(cube).xpos.copy()

    def cube_box_in_camera(
        self, x: float, y: float, yaw: float, camera: str = "front"
    ) -> tuple[float, float, float, float] | None:
        """Pixel box (u0, v0, u1, v1) a cube resting at (x, y, yaw) would cover; None if partly behind the camera."""
        height, width = CAMERA_SHAPES[camera]
        cam = self.data.cam(camera)
        floor_z = self.data.geom("floor").xpos[2]
        c, s, h = np.cos(yaw), np.sin(yaw), CUBE_HALF_SIZE
        corners = [
            (x + c * dx - s * dy, y + s * dx + c * dy, floor_z + h + dz)
            for dx in (-h, h)
            for dy in (-h, h)
            for dz in (-h, h)
        ]
        fovy = float(self.model.cam(camera).fovy[0])
        pixels = [
            project_point(np.array(p), cam.xpos, cam.xmat.reshape(3, 3), fovy, width, height) for p in corners
        ]
        if any(p is None for p in pixels):
            return None
        us, vs = zip(*pixels, strict=True)
        return (min(us), min(vs), max(us), max(vs))
