"""Builds the Ekumen LeKiwi MuJoCo model with the wrist camera mounted on the *other* side of the gripper.

Ekumen's SO-ARM100 model mounts the wrist camera (mount + camera meshes + MuJoCo camera) on the right of
the gripper; our robot has it on the left. Everything is mirrored across the gripper's center plane,
which in the Fixed_Jaw frame is z = 0 (+z = robot left at wrist_roll = 0), with M = diag(1, 1, -1):

    mirrored point = F M (B C G) x
                   = F (M B M) (M C M) (M G S) (S x)      S = diag(1, 1, -1) applied to the mesh (scale)

so each body frame T becomes M T M, each mesh geom frame becomes M G S with a z-mirrored copy of its mesh,
and the MuJoCo camera frame K becomes M K M_CAM (M_CAM = diag(-1, 1, 1) keeps the optical axis -z).
All the new rotations are proper; inertial frames are mirrored too (ipos -> M ipos, I -> M I M).
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

MOUNT_BODIES = ("wrist_camera_mount_link", "wrist_camera_link")  # parent -> child, hanging off Fixed_Jaw
CAMERA_NAME = "wrist"
MIRROR = np.diag([1.0, 1.0, -1.0])  # reflection across the gripper's center plane, Fixed_Jaw frame
MESH_FLIP = np.diag([1.0, 1.0, -1.0])  # reflection applied to the mesh itself (negative z scale)
CAMERA_FLIP = np.diag([-1.0, 1.0, 1.0])  # keeps the camera's optical axis (-z) and image up (+y)
MIRRORED_SUFFIX = "_mirrored"


def _quat_to_mat(quat: np.ndarray) -> np.ndarray:
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, np.asarray(quat, dtype=float))
    return mat.reshape(3, 3)


def _mat_to_quat(mat: np.ndarray) -> np.ndarray:
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, mat.flatten())
    return quat


def _set_frame(element, pos: np.ndarray, rot: np.ndarray) -> None:
    element.pos = pos.tolist()
    element.alt.type = mujoco.mjtOrientation.mjORIENTATION_QUAT
    element.quat = _mat_to_quat(rot).tolist()


def _mirror_inertial(body) -> None:
    body.ipos = (MIRROR @ np.asarray(body.ipos)).tolist()
    ixx, iyy, izz, ixy, ixz, iyz = body.fullinertia
    if not np.isnan(ixx):  # M I M with M = diag(1, 1, -1) flips the xz and yz products
        body.fullinertia = [ixx, iyy, izz, ixy, -ixz, -iyz]


def _resolve_mesh_file(spec: mujoco.MjSpec, file: str) -> str:
    path = Path(file)
    if path.is_absolute() and path.exists():
        return str(path)
    matches = sorted(Path(spec.modelfiledir).rglob(path.name))
    if not matches:
        raise FileNotFoundError(f"Mesh file {file!r} not found under {spec.modelfiledir}")
    return str(matches[0])


def _mirrored_mesh_name(spec: mujoco.MjSpec, mesh_name: str) -> str:
    """Adds (once) a z-mirrored copy of a mesh asset and returns its name."""
    new_name = mesh_name + MIRRORED_SUFFIX
    if spec.mesh(new_name) is None:
        original = spec.mesh(mesh_name)
        spec.add_mesh(
            name=new_name,
            file=_resolve_mesh_file(spec, original.file),
            scale=(np.asarray(original.scale) * np.diag(MESH_FLIP)).tolist(),
        )
    return new_name


def _mirror_geoms(spec: mujoco.MjSpec, body) -> None:
    for geom in body.geoms:
        if not np.allclose(geom.alt.euler, 0.0) or not np.allclose(geom.quat, [1, 0, 0, 0]):
            raise NotImplementedError(f"Mirroring a rotated geom in {body.name!r} is not supported")
        rot = MIRROR @ MESH_FLIP if geom.type == mujoco.mjtGeom.mjGEOM_MESH else MIRROR @ MIRROR
        if geom.type == mujoco.mjtGeom.mjGEOM_MESH:
            geom.meshname = _mirrored_mesh_name(spec, geom.meshname)
        _set_frame(geom, MIRROR @ np.asarray(geom.pos), rot)


def build_mirrored_wrist_camera_model(scene_path: str) -> mujoco.MjModel:
    """Compiles the scene with the wrist camera chain mirrored to the other side of the gripper."""
    spec = mujoco.MjSpec.from_file(scene_path)
    resolved = spec.compile()  # body/camera orientations given as euler angles, resolved to quaternions
    for name in MOUNT_BODIES:
        body = spec.body(name)
        rot = _quat_to_mat(resolved.body(name).quat)
        _set_frame(body, MIRROR @ resolved.body(name).pos, MIRROR @ rot @ MIRROR)
        _mirror_inertial(body)
        _mirror_geoms(spec, body)
    camera = spec.camera(CAMERA_NAME)
    cam_rot = _quat_to_mat(resolved.camera(CAMERA_NAME).quat)
    _set_frame(camera, MIRROR @ resolved.camera(CAMERA_NAME).pos, MIRROR @ cam_rot @ CAMERA_FLIP)
    return spec.compile()
