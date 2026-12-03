"""Grasp IK for the Ekumen LeKiwi model (SO-ARM100 arm), used by the scripted policy.

Gripper frame facts (measured on the model, Fixed_Jaw body frame):
  - the fingers point along -y (approach axis),
  - the jaws close along x: fixed pads at x ~ +0.011, the moving jaw swings in from -x,
  - z = 0 is the gripper's center plane.
TCP_IN_FIXED_JAW is where the center of a 32 mm cube sits when the jaws close on it.

The solver is damped least squares on the 5 arm joints, tracking a TCP position plus the approach and
closing axes. A cube has 4 grasp yaws; each is tried and the one that converges with the smallest
wrist roll is kept.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

ARM_JOINTS = ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll")
GRIPPER_BODY = "Fixed_Jaw"
SHOULDER_BODY = "Rotation_Pitch"
TCP_IN_FIXED_JAW = np.array([-0.006, -0.085, 0.0])
ORIENTATION_WEIGHT = 0.3  # metres per radian: trades orientation error against position error
DAMPING = 1e-4
MAX_ITERS = 300
POSITION_TOL_M = 0.003
ANGLE_TOL_DEG = 3.0


@dataclass(frozen=True)
class IKResult:
    joints_deg: tuple[float, ...]  # ARM_JOINTS order, degrees (lerobot units)
    position_error_m: float
    angle_error_deg: float

    @property
    def ok(self) -> bool:
        return self.position_error_m <= POSITION_TOL_M and self.angle_error_deg <= ANGLE_TOL_DEG


def face_yaws(yaw: float) -> list[float]:
    """The 4 horizontal closing directions that squeeze opposite faces of a cube with this yaw."""
    return [yaw + k * np.pi / 2 for k in range(4)]


def gripper_axes(yaw: float, radial: np.ndarray, tilt: float) -> tuple[np.ndarray, np.ndarray]:
    """Desired (approach, closing) world axes.

    tilt=0 points the fingers straight down; tilt>0 leans them away from the robot along `radial`.
    The closing axis is the horizontal direction `yaw`, made perpendicular to the approach axis.
    """
    radial = np.asarray(radial, dtype=float)
    radial = radial / np.linalg.norm(radial)
    approach = np.array([radial[0] * np.sin(tilt), radial[1] * np.sin(tilt), -np.cos(tilt)])
    horizontal = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    closing = horizontal - approach * (horizontal @ approach)
    return approach, closing / np.linalg.norm(closing)


class GraspIK:
    """IK on a private MjData copy: never touches the simulation's own state."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self.work = mujoco.MjData(model)
        joints = [model.joint(name) for name in ARM_JOINTS]
        self.qpos_adr = np.array([model.jnt_qposadr[j.id] for j in joints])
        self.dof_adr = np.array([model.jnt_dofadr[j.id] for j in joints])
        self.lower = np.array([j.range[0] for j in joints])
        self.upper = np.array([j.range[1] for j in joints])
        self.body_id = model.body(GRIPPER_BODY).id

    def _forward(self, qpos: np.ndarray, arm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.work.qpos[:] = qpos
        self.work.qpos[self.qpos_adr] = arm
        mujoco.mj_kinematics(self.model, self.work)
        mujoco.mj_comPos(self.model, self.work)
        rot = self.work.xmat[self.body_id].reshape(3, 3)
        return self.work.xpos[self.body_id] + rot @ TCP_IN_FIXED_JAW, rot

    def _solve_axes(
        self,
        qpos: np.ndarray,
        target: np.ndarray,
        approach: np.ndarray,
        closing: np.ndarray,
        seed: np.ndarray,
    ) -> IKResult:
        arm = seed.copy()
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        for _ in range(MAX_ITERS):
            tcp, rot = self._forward(qpos, arm)
            rot_err = np.cross(-rot[:, 1], approach) + np.cross(rot[:, 0], closing)
            err = np.concatenate([target - tcp, ORIENTATION_WEIGHT * rot_err])
            mujoco.mj_jac(self.model, self.work, jacp, jacr, tcp, self.body_id)
            jac = np.vstack([jacp[:, self.dof_adr], ORIENTATION_WEIGHT * jacr[:, self.dof_adr]])
            step = jac.T @ np.linalg.solve(jac @ jac.T + DAMPING * np.eye(6), err)
            arm = np.clip(arm + step, self.lower, self.upper)
        tcp, rot = self._forward(qpos, arm)
        angle = max(
            np.degrees(np.arccos(np.clip(-rot[:, 1] @ approach, -1.0, 1.0))),
            np.degrees(np.arccos(np.clip(abs(rot[:, 0] @ closing), -1.0, 1.0))),
        )
        return IKResult(tuple(np.degrees(arm).tolist()), float(np.linalg.norm(target - tcp)), float(angle))

    def solve(
        self,
        qpos: np.ndarray,
        target: np.ndarray,
        cube_yaw: float,
        seed_deg: np.ndarray,
        tilt: float = 0.0,
    ) -> IKResult:
        """Joint angles putting the TCP at `target` (world) with the fingers down, squeezing the cube faces.

        `qpos` is the full simulation state (the base pose matters); `seed_deg` the starting arm guess.
        """
        target = np.asarray(target, dtype=float)
        self._forward(qpos, np.radians(seed_deg))
        shoulder_pos = self.work.xpos[self.model.body(SHOULDER_BODY).id]
        radial = np.array([target[0] - shoulder_pos[0], target[1] - shoulder_pos[1], 0.0])
        if np.linalg.norm(radial) < 1e-6:
            radial = np.array([1.0, 0.0, 0.0])
        results = [
            self._solve_axes(qpos, target, *gripper_axes(yaw, radial, tilt), np.radians(seed_deg))
            for yaw in face_yaws(cube_yaw)
        ]
        good = [r for r in results if r.ok]
        if good:
            return min(good, key=lambda r: abs(r.joints_deg[-1]))
        return min(results, key=lambda r: (r.position_error_m, r.angle_error_deg))
