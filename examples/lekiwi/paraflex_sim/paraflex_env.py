"""MuJoCo port of the Isaac Sim task LeIsaac-LeKiwi-NewEnv-ParaFlex-v0 (LeKiwi with the ParaFlex gripper), one env,
stepped synchronously at the dataset rate.

Actions and observations use the units of the real LeKiwi client and of the dataset jjjff/paraflex-seperate:
  - arm_*.pos: degrees of the real arm calibration (dataset angles). The sim joints are the angles of the Isaac robot:
    sim = dataset - offset, with the offset set of the config (`export.offset_set`, C for the ParaFlex robot).
  - arm_gripper.pos: 0 (closed) .. 100 (open). The command goes through the servo model of paraflex.yaml
    (robot.servo: dead time, rate limit, max), then to the jaw actuator of the ParaFlex MJCF; the reading is the jaw
    opening on the same 0..100 scale.
  - x.vel, y.vel, theta.vel: base velocity in the robot frame, forward m/s, left m/s, counter-clockwise deg/s (the
    LeKiwi client convention). The sim base moves on planar joints (no wheel physics), as in Isaac.
  - front, wrist: RGB uint8 480 x 640 (the wrist camera is landscape, as stored in the dataset), sent through a JPEG
    round trip like the robot's stream.

    from paraflex_env import ParaFlexLeKiwiSim
    with ParaFlexLeKiwiSim("real_grab_cube.yaml") as sim:
        obs = sim.reset(seed=0)
        obs = sim.step({"arm_gripper.pos": 100.0, ...})
"""

from __future__ import annotations

import math
import threading
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import mujoco
import numpy as np
from paraflex_config import (
    ARM,
    ASSETS,
    CONFIG_DIR,
    STATE_NAMES,
    dataset_to_sim_deg,
    load_config,
    opening_to_gripper_pct,
    sim_to_dataset_deg,
)

ARM_KEYS = tuple(f"arm_{j}.pos" for j in ARM)
GRIPPER_KEY = "arm_gripper.pos"
BASE_KEYS = ("x.vel", "y.vel", "theta.vel")
GRIPPER_CTRL_MAX = 2.30251  # rad of the jaw servo at 100 % (ParaFlex MJCF actuator `gripper`)
JPEG_QUALITY = 90
CAMERAS = ("front", "wrist")
ROBOT_R = 0.17  # base footprint radius of the Isaac judge (lekiwi_scene/scripted.py): yaw counts as travel of the rim
NEAR_CLIP_M = 0.01  # camera near clip of the Isaac task (clipping_range 0.01 .. 50 m)


@dataclass
class ServoModel:
    """The follower gripper of the real set: the reading follows the command `dead_s` later, at `rate_pct_s` at most,
    and never above `max_pct` (paraflex.yaml robot.servo, fitted to 100 real episodes)."""

    dead_s: float
    rate_pct_s: float
    max_pct: float
    dt: float
    start_pct: float = 0.0
    _queue: deque = field(default_factory=deque)
    _out: float = 0.0

    def reset(self, pct: float) -> None:
        n = max(0, round(self.dead_s / self.dt))
        self._queue = deque([pct] * n, maxlen=n if n else None)
        self._out = min(pct, self.max_pct)

    def __call__(self, cmd: float) -> float:
        if self._queue.maxlen:
            delayed = self._queue[0]
            self._queue.append(cmd)
        else:
            delayed = cmd
        target = min(delayed, self.max_pct)
        step = self.rate_pct_s * self.dt
        self._out += float(np.clip(target - self._out, -step, step))
        return self._out


def yaw_of(quat_wxyz) -> float:
    w, x, y, z = quat_wxyz
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class ParaFlexLeKiwiSim:
    def __init__(
        self,
        config: str = "real_grab_cube.yaml",
        fps: int = 30,
        cameras: tuple[str, ...] = CAMERAS,
        jpeg: bool = True,
        view: bool = False,
        rebuild: bool = False,
        servo_dead_s: float | None = 0.0,
        arm_delay_frames: int = 5,
        cube_color: int | None = None,
        wrist_fovy_deg: float | None = None,
    ) -> None:
        """cube_color: index into the cube's color_choices (None: random per episode). wrist_fovy_deg: override the
        wrist camera's vertical field of view (None: the Isaac placeholder of paraflex.yaml, 70 deg)."""
        self.config_name = config
        self.cfg = load_config(config)
        xml = ASSETS / f"{Path(config).stem}.xml"
        # rebuild when the XML is older than what it is made of (the config, the builder, the exported assets)
        sources = (
            CONFIG_DIR / config,
            Path(__file__).with_name("build_scene.py"),
            ASSETS / "generated" / "manifest.json",
        )
        if (
            rebuild
            or not xml.exists()
            or xml.stat().st_mtime < max(s.stat().st_mtime for s in sources if s.exists())
        ):
            from build_scene import build  # noqa: PLC0415

            build(config)
        self.model = mujoco.MjModel.from_xml_path(str(xml))
        self.data = mujoco.MjData(self.model)
        self.cube_color = cube_color
        # MuJoCo's near clip is relative (vis.map.znear x model extent), so it changed with the scene size (45 mm in
        # the real-set scenes, 19 mm in the arena) and cut away the fins and jaws close to the lenses. Isaac clips at
        # 10 mm (leisaac tasks/template/lekiwi_env_cfg.py clipping_range=(0.01, 50.0)).
        self.model.vis.map.znear = NEAR_CLIP_M / self.model.stat.extent
        if wrist_fovy_deg is not None:
            self.model.cam_fovy[self.model.camera("wrist").id] = wrist_fovy_deg
        self.fps = fps
        self.substeps = max(1, round(1.0 / (fps * self.model.opt.timestep)))
        self.offset_set = self.cfg.get("export", {}).get("offset_set", "C")
        self.jpeg = jpeg
        m = self.model
        self._arm_qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in ARM])
        self._arm_act = np.array([m.actuator(j).id for j in ARM])
        self._grip_act = m.actuator("gripper").id
        self._jaw_qadr = m.jnt_qposadr[m.joint("paraflex_left_jaw").id]
        self._jaw_r_qadr = m.jnt_qposadr[m.joint("paraflex_right_jaw").id]
        self._base_qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in ("base_x", "base_y", "base_theta")])
        self._base_dadr = np.array([m.jnt_dofadr[m.joint(j).id] for j in ("base_x", "base_y", "base_theta")])
        self._base_act = np.array([m.actuator(j).id for j in ("base_x", "base_y", "base_theta")])
        self._arm_ctrlrange = m.actuator_ctrlrange[self._arm_act]
        servo = self.cfg["robot"].get("servo", {"dead_s": 0.0, "rate_pct_s": 1e9, "max_pct": 100.0})
        # Gripper. Isaac: dead_s 0.117 = 0.167 s real lag - one 60 Hz step of recording order - its 33 ms jaw PD lag.
        # Here the MJCF jaw (servo armature and damping reflected onto it) already lags the command 9-11 frames against
        # the real 7-9 (replay of real episodes, eval_smolvla.py --replay), so no dead time is added by default
        # (servo_dead_s=None takes the Isaac value). Rate limit and max of paraflex.yaml stay.
        self.servo = ServoModel(
            servo["dead_s"] if servo_dead_s is None else servo_dead_s,
            servo["rate_pct_s"],
            servo["max_pct"],
            1.0 / fps,
        )
        # Arm. The real follower reads its command 5-7 frames late on every joint (replay of real episodes); the sim
        # arm, like Isaac's, follows within a frame. arm_delay_frames delays the arm command by a pure dead time
        # (0 = Isaac's behaviour).
        self.arm_delay = deque(maxlen=arm_delay_frames) if arm_delay_frames > 0 else None
        self.cameras = cameras
        self.renderers = {}
        for cam in cameras:
            w, h = (int(v) for v in m.cam_resolution[m.camera(cam).id])
            self.renderers[cam] = mujoco.Renderer(m, height=h, width=w)
        self._seg_renderers: dict[str, mujoco.Renderer] = {}  # segment(): no multisampling
        # the passive viewer runs in a daemon thread that its handle does not expose: keep it, close() joins it (else
        # glfw.terminate at interpreter exit can run while the viewer still tears down, and the process segfaults)
        before = set(threading.enumerate())
        self.viewer = mujoco.viewer.launch_passive(m, self.data) if view else None
        self._viewer_threads = set(threading.enumerate()) - before
        self.rng = np.random.default_rng(0)
        self.target_id = self.cfg.get("task", {}).get("target_id")
        self.instruction = self.cfg.get("task", {}).get("instruction", "")
        self.last_action: dict[str, float] = {}
        self.reset_judge()

    # ------------------------------------------------------------------------------------------------ lifecycle
    def close(self) -> None:
        for r in [*self.renderers.values(), *self._seg_renderers.values()]:
            r.close()
        if self.viewer is not None:
            self.viewer.close()
            for t in self._viewer_threads:
                t.join(timeout=5.0)
            self.viewer = None

    def __enter__(self) -> ParaFlexLeKiwiSim:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------------------------------------------------ state helpers
    @property
    def base_pose(self) -> tuple[float, float, float]:
        x, y, th = self.data.qpos[self._base_qadr]
        return float(x), float(y), float(th)

    def set_base_pose(self, x: float, y: float, yaw_rad: float) -> None:
        self.data.qpos[self._base_qadr] = [x, y, yaw_rad]
        self.data.qvel[self._base_dadr] = 0.0

    def set_arm_sim(self, q_rad, opening_m: float) -> None:
        self.data.qpos[self._arm_qadr] = q_rad
        self.data.qpos[self._jaw_qadr] = opening_m
        self.data.qpos[self._jaw_r_qadr] = opening_m
        self.data.ctrl[self._arm_act] = q_rad
        self.data.ctrl[self._grip_act] = self._pct_to_ctrl(opening_to_gripper_pct(opening_m))

    def object_pose(self, oid: str) -> tuple[np.ndarray, np.ndarray]:
        b = self.data.body(oid)
        return b.xpos.copy(), b.xquat.copy()

    def set_object_pose(self, oid: str, x: float, y: float, yaw_deg: float, z: float | None = None) -> None:
        ocfg = self.cfg["objects"][oid]
        z = ocfg.get("z", 0.0) if z is None else z
        q = np.array([math.cos(math.radians(yaw_deg) / 2), 0, 0, math.sin(math.radians(yaw_deg) / 2)])
        body = self.model.body(oid)
        if body.mocapid[0] >= 0:
            self.data.mocap_pos[body.mocapid[0]] = [x, y, z]
            self.data.mocap_quat[body.mocapid[0]] = q
        else:
            j = self.model.joint(f"{oid}_free")
            a, d = self.model.jnt_qposadr[j.id], self.model.jnt_dofadr[j.id]
            self.data.qpos[a : a + 7] = [x, y, z, *q]
            self.data.qvel[d : d + 6] = 0.0

    def paint_objects(self) -> None:
        """Objects with `color_choices` in the config (real_scene.yaml: the cube, orange / yellow / white, sRGB) get one
        of them per episode, as the Isaac export paints them (tools/new_env/to_lerobot.py)."""
        self.object_colors = {}
        for oid, ocfg in self.cfg.get("objects", {}).items():
            choices = ocfg.get("color_choices")
            if not choices or oid not in self._object_ids():
                continue
            rgb = (
                choices[int(self.rng.integers(len(choices)))]
                if self.cube_color is None
                else choices[self.cube_color]
            )
            body = self.model.body(oid).id
            for g in range(self.model.ngeom):
                if self.model.geom_bodyid[g] == body and self.model.geom_group[g] == 2:
                    self.model.geom_matid[g] = -1
                    self.model.geom_rgba[g] = [*rgb, 1.0]
            self.object_colors[oid] = rgb

    def clear_command_history(self) -> None:
        """Forget delayed commands: the arm delay refills with the current targets, the gripper servo starts at the
        current jaw reading."""
        if self.arm_delay is not None:
            self.arm_delay.clear()
        self.servo.reset(float(opening_to_gripper_pct(self.data.qpos[self._jaw_qadr])))

    @staticmethod
    def _pct_to_ctrl(pct) -> float:
        return float(np.clip(pct, 0.0, 100.0)) / 100.0 * GRIPPER_CTRL_MAX

    # ------------------------------------------------------------------------------------------------ reset / step
    def reset(
        self,
        seed: int | None = None,
        layout: Mapping[str, tuple[float, float, float]] | None = None,
        robot_pose: tuple[float, float, float] | None = None,
        settle_s: float = 0.5,
    ) -> dict:
        """Fresh episode: robot at its config pose (or robot_pose = x, y, yaw_deg), arm at robot.arm_start, objects at
        their config poses, then `layout` (object id -> x, y, yaw_deg) or, without it, a sampled target pose."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        rx, ry, ryaw = robot_pose or self.cfg["robot"]["pose"]
        self.set_base_pose(rx, ry, math.radians(ryaw))
        start = np.asarray(self.cfg["robot"]["arm_start"], dtype=float)
        self.set_arm_sim(start[:5], start[5])
        for oid, ocfg in self.cfg.get("objects", {}).items():
            if oid in self._object_ids():
                self.set_object_pose(oid, *ocfg["pose"])
        if layout is None and self.target_id:
            layout = {self.target_id: self.sample_target_pose()}
        for oid, (x, y, yaw) in (layout or {}).items():
            self.set_object_pose(oid, x, y, yaw)
        self.paint_objects()
        mujoco.mj_forward(self.model, self.data)
        start_pct = float(opening_to_gripper_pct(start[5]))
        self.servo.reset(start_pct)
        hold = dict(zip(STATE_NAMES, self.state_vector(), strict=True))
        hold.update({GRIPPER_KEY: start_pct, "x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0})
        self.clear_command_history()
        self.reset_judge()
        for _ in range(max(1, round(settle_s * self.fps))):
            self.step(hold, render=False)
        self.clear_command_history()
        self.reset_judge()
        return self.observation()

    def _object_ids(self) -> list[str]:
        ids = []
        for oid in self.cfg.get("objects", {}):
            try:
                self.model.body(oid)
                ids.append(oid)
            except KeyError:
                pass
        return ids

    def sample_target_pose(self, max_tries: int = 200) -> tuple[float, float, float]:
        """A pose of the target object in the reach region of its config (robot frame: r, bearing; + = right), away
        from the other objects. Simpler than the Isaac sampler: no grasp plan check and no rendered visibility check
        here (see visible_px())."""
        ocfg = self.cfg["objects"][self.target_id]
        reach = (ocfg.get("random") or {}).get("reach") or {"r": [0.25, 0.40], "bearing_deg": [-35.0, 35.0]}
        rx, ry, ryaw = self.cfg["robot"]["pose"]
        others = [np.array(o["pose"][:2]) for k, o in self.cfg["objects"].items() if k != self.target_id]
        go = np.array(ocfg.get("grasp_offset", [0.0, 0.0, 0.0]))
        for _ in range(max_tries):
            r = self.rng.uniform(*reach["r"])
            b = math.radians(self.rng.uniform(*reach["bearing_deg"]))
            yaw = self.rng.uniform(-180.0, 180.0)
            # robot forward is +y of the base frame; bearing + = to the right (-x of the base frame... see Isaac README)
            heading = math.radians(ryaw) + math.pi / 2 - b
            gx, gy = rx + r * math.cos(heading), ry + r * math.sin(heading)
            c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
            x, y = (
                gx - (c * go[0] - s * go[1]),
                gy - (s * go[0] + c * go[1]),
            )  # the grasp point lands on (gx, gy)
            if all(np.linalg.norm(np.array([x, y]) - o) > 0.07 for o in others):
                return x, y, yaw
        raise RuntimeError("no free target pose")

    def step(self, action: Mapping[str, float], render: bool = True) -> dict | None:
        """One control step (1/fps s). `action`: LeKiwi client keys in dataset units; missing keys hold."""
        a = {**self.last_action, **{k: float(v) for k, v in action.items()}}
        self.last_action = a
        if all(k in a for k in ARM_KEYS):
            q = np.radians(dataset_to_sim_deg([a[k] for k in ARM_KEYS], self.offset_set))
            if self.arm_delay is not None:
                if not self.arm_delay:  # first command after a reset: the queue starts full of the held pose
                    self.arm_delay.extend([self.data.ctrl[self._arm_act].copy()] * self.arm_delay.maxlen)
                delayed = self.arm_delay[0]
                self.arm_delay.append(q)
                q = delayed
            self.data.ctrl[self._arm_act] = np.clip(q, self._arm_ctrlrange[:, 0], self._arm_ctrlrange[:, 1])
        if GRIPPER_KEY in a:
            self.data.ctrl[self._grip_act] = self._pct_to_ctrl(self.servo(a[GRIPPER_KEY]))
        fwd, left, rot = (a.get(k, 0.0) for k in BASE_KEYS)
        yaw = self.data.qpos[self._base_qadr[2]]
        # base frame: +y forward, +x right (Isaac lekiwi.usd); world velocity of the base origin
        vx_b, vy_b = -left, fwd
        self.data.ctrl[self._base_act] = [
            math.cos(yaw) * vx_b - math.sin(yaw) * vy_b,
            math.sin(yaw) * vx_b + math.cos(yaw) * vy_b,
            math.radians(rot),
        ]
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
        if self.viewer is not None:
            self.viewer.sync()
        self._update_success()
        return self.observation() if render else None

    # ------------------------------------------------------------------------------------------------ observation
    def state_vector(self) -> np.ndarray:
        arm = sim_to_dataset_deg(np.degrees(self.data.qpos[self._arm_qadr]), self.offset_set)
        grip = float(opening_to_gripper_pct(self.data.qpos[self._jaw_qadr]))
        vx, vy, w = self.data.qvel[self._base_dadr]
        yaw = self.data.qpos[self._base_qadr[2]]
        vx_b = math.cos(yaw) * vx + math.sin(yaw) * vy
        vy_b = -math.sin(yaw) * vx + math.cos(yaw) * vy
        return np.array([*arm, grip, vy_b, -vx_b, math.degrees(w)], dtype=np.float32)

    def render(self, cam: str) -> np.ndarray:
        r = self.renderers[cam]
        r.update_scene(self.data, camera=cam)
        img = r.render()
        if self.jpeg:
            ok, buf = cv2.imencode(
                ".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
            )
            img = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        return img

    def observation(self) -> dict:
        obs = {k: float(v) for k, v in zip(STATE_NAMES, self.state_vector(), strict=True)}
        for cam in self.cameras:
            obs[cam] = self.render(cam)
        return obs

    def show_in_viewer(self, images: Mapping[str, np.ndarray], width: int = 320) -> None:
        """Draw images (e.g. the policy cameras of an observation) as insets along the bottom of the viewer window,
        left to right. No-op without a viewer."""
        if self.viewer is None or not self.viewer.is_running():
            return
        vp = self.viewer.viewport
        if vp is None:
            return
        tiles, x = [], vp.left
        for img in images.values():
            h = round(width * img.shape[0] / img.shape[1])
            tiles.append((mujoco.MjrRect(x, vp.bottom, width, h), cv2.resize(img, (width, h))))
            x += width
        self.viewer.set_images(tiles)

    # ------------------------------------------------------------------------------------------------ task
    def gripper_point(self) -> np.ndarray:
        return self.data.site("gripper_point").xpos.copy()

    def command_gripper_point(self, action: Mapping[str, float]) -> np.ndarray:
        """World position of the gripper point for the commanded arm pose (dataset units), base where it is now."""
        if not hasattr(self, "_fk"):
            self._fk = mujoco.MjData(self.model)
        self._fk.qpos[:] = self.data.qpos
        self._fk.qpos[self._arm_qadr] = np.radians(
            dataset_to_sim_deg([action[k] for k in ARM_KEYS], self.offset_set)
        )
        mujoco.mj_kinematics(self.model, self._fk)
        return self._fk.site("gripper_point").xpos.copy()

    def target_centre(self) -> np.ndarray:
        """The reference point of the Isaac judge: object origin + half its height (pick.py held())."""
        pos = self.object_pose(self.target_id)[0]
        return pos + np.array([0.0, 0.0, self.cfg["objects"][self.target_id]["size"][2] / 2])

    def _scene_state(self) -> list[np.ndarray]:
        """Base (x, y, yaw as travel of the base rim) and the other objects (positions; drawer joints), as Judge._scene."""
        x, y, yaw = self.base_pose
        out = [np.array([x, y, yaw * ROBOT_R])]
        for oid in self._object_ids():
            if oid == self.target_id:
                continue
            out.append(self.object_pose(oid)[0])
            for j in range(self.model.njnt):
                if self.model.joint(j).name.startswith(f"{oid}_Slide"):
                    out.append(
                        self.data.qpos[self.model.jnt_qposadr[j] : self.model.jnt_qposadr[j] + 1].copy()
                    )
        return out

    def _update_success(self) -> None:
        """Isaac's Judge (leisaac lekiwi_new_env/pick.py): success = held() true without a break for held_s, with
        held() = object z >= lift_m, |object centre - gripper point| <= tcp_dist_m, base and scene not moved, and the
        arm back within rest_tol_rad of robot.arm_start. The scene reference follows the scene for scene_settle_s."""
        if not self.target_id:
            return
        rule = self.cfg["task"]["success"]
        now = self._scene_state()
        if self._age < rule.get("scene_settle_s", 0.0):
            self._scene_ref[1:] = [v.copy() for v in now[1:]]
        self._age += 1.0 / self.fps
        shift = [float(np.linalg.norm(a - b)) for a, b in zip(now, self._scene_ref, strict=True)]
        pos = self.object_pose(self.target_id)[0]
        arm_err = float(
            np.abs(self.data.qpos[self._arm_qadr] - np.asarray(self.cfg["robot"]["arm_start"][:5])).max()
        )
        tcp = float(np.linalg.norm(self.target_centre() - self.gripper_point()))
        ok = (
            pos[2] >= rule["lift_m"]
            and tcp <= rule["tcp_dist_m"]
            and shift[0] <= rule.get("base_shift_m", np.inf)
            and max(shift[1:], default=0.0) <= rule.get("scene_shift_m", np.inf)
            and ("rest_tol_rad" not in rule or arm_err <= rule["rest_tol_rad"])
        )
        self._held_steps = self._held_steps + 1 if ok else 0
        # a looser criterion for policies trained on the real set (whose episodes end at their own rest pose, up to
        # ~10 deg of pan away from robot.arm_start): lifted and held at the gripper for held_s, anywhere
        lifted = pos[2] >= rule["lift_m"] and tcp <= rule["tcp_dist_m"]
        self._lift_steps = self._lift_steps + 1 if lifted else 0
        self._status = {
            "lift_m": float(pos[2]),
            "tcp_dist_m": tcp,
            "base_shift_m": shift[0],
            "scene_shift_m": max(shift[1:], default=0.0),
            "arm_err_rad": arm_err,
            "held_s": self._held_steps / self.fps,
        }
        self._success = self._success or self._held_steps / self.fps >= rule["held_s"] - 1e-9
        self._lift_success = self._lift_success or self._lift_steps / self.fps >= rule["held_s"] - 1e-9

    def reset_judge(self) -> None:
        self._scene_ref, self._age, self._held_steps, self._success = self._scene_state(), 0.0, 0, False
        self._lift_steps, self._lift_success = 0, False
        self._status = {}

    def task_status(self) -> dict:
        """success: the Isaac judge (object held AND arm back at robot.arm_start); lift_success: lifted and held."""
        return {**self._status, "success": self._success, "lift_success": self._lift_success}

    def segment(self, cam: str) -> np.ndarray:
        """Segmentation render of a camera: (H, W, 2) object id and object type per pixel. Its own renderer without
        multisampling: the 4x offscreen multisampling of the image renderers blends the id colours at edges, which then
        decode to unrelated geoms (scattered pixels of objects that are out of view)."""
        if cam not in self._seg_renderers:
            m = self.model
            w, h = (int(v) for v in m.cam_resolution[m.camera(cam).id])
            samples = m.vis.quality.offsamples
            m.vis.quality.offsamples = 0  # read when the renderer's GL context is made
            try:
                self._seg_renderers[cam] = mujoco.Renderer(m, height=h, width=w)
            finally:
                m.vis.quality.offsamples = samples
            self._seg_renderers[cam].enable_segmentation_rendering()
        r = self._seg_renderers[cam]
        r.update_scene(self.data, camera=cam)
        return r.render()

    def visible_px(self, oid: str, cam: str) -> int:
        """Pixels of an object in a camera image that nothing hides (segmentation render)."""
        seg = self.segment(cam)
        body_ids = {b for b in range(self.model.nbody) if self._root_name(b) == oid}
        geom_ids = [g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] in body_ids]
        geom_px = seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
        return int((geom_px & np.isin(seg[..., 0], geom_ids)).sum()) if geom_ids else 0

    def _root_name(self, b: int) -> str:
        while self.model.body_parentid[b] != 0:
            b = self.model.body_parentid[b]
        return self.model.body(b).name


import mujoco.viewer  # noqa: E402  (after mujoco; only used with view=True)
