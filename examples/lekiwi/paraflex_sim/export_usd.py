"""Export the Isaac Sim assets of the LeKiwi + ParaFlex project to meshes and a JSON manifest for build_scene.py.

Needs usd-core (pxr), which the lerobot environment does not have; use a separate venv:

    uv venv ~/paraflex_ref/.venv-usd --python 3.12 && VIRTUAL_ENV=~/paraflex_ref/.venv-usd uv pip install usd-core numpy
    ~/paraflex_ref/.venv-usd/bin/python examples/lekiwi/paraflex_sim/export_usd.py --isaac-root ~/paraflex_ref/lekiwi_paraflex_newenv

Reads (never writes) the Isaac project folder lekiwi_paraflex_newenv:
  - leisaac/assets/robots/lekiwi.usd: the LeKiwi base and the SO-ARM100 arm links up to the wrist (meshes, joints, masses).
  - outputs/assets/lekiwi_paraflex/lekiwi_paraflex_soft.usd + .json: where Isaac mounted the ParaFlex gripper on the
    lekiwi `gripper` body (from the jaw joint frames), and the wrist camera pose.
  - every object USD that a config in configs/new_env names (new_env/isaacsim/assets, outputs/assets/boxes,
    small_objects, screws): visual meshes, collision shapes, masses, drawer joints. The manifest keys them by that path.
Writes assets/generated/ next to this file: OBJ meshes and manifest.json.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

HERE = Path(__file__).resolve().parent
ROBOT_LINKS = (
    "base",
    "wheel_back",
    "wheel_left",
    "wheel_right",
    "shoulder",
    "upper_arm",
    "lower_arm",
    "wrist",
    "gripper",
)
ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")


def config_usds(root: Path) -> list[str]:
    """Every object USD that a config of the package names (objects.<id>.usd, relative to the package root)."""
    import yaml  # noqa: PLC0415  (the venv of this script needs pyyaml too)

    usds = set()
    for path in sorted((root / "configs" / "new_env").glob("*.yaml")):
        raw = yaml.safe_load(path.read_text()) or {}
        for o in (raw.get("objects") or {}).values():
            if isinstance(o, dict) and o.get("usd"):
                usds.add(o["usd"])
    return sorted(usds)


# ----------------------------------------------------------------------------------------------- math helpers
def mat(prim, cache: UsdGeom.XformCache) -> np.ndarray:
    """4x4 local-to-world of a prim, column-vector convention (USD matrices are row-vector)."""
    return np.array(cache.GetLocalToWorldTransform(prim)).T


def quat_to_mat(q_wxyz) -> np.ndarray:
    w, x, y, z = q_wxyz
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def mat_to_quat(r: np.ndarray) -> list[float]:
    """Rotation matrix -> unit quaternion wxyz with w >= 0."""
    t = np.trace(r)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(r)))
        if i == 0:
            s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
            q = [(r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s]
        elif i == 1:
            s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
            q = [(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s]
        else:
            s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
            q = [(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s]
    q = np.array(q) / np.linalg.norm(q)
    return (q if q[0] >= 0 else -q).tolist()


def tf(pos, q_wxyz) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = quat_to_mat(q_wxyz)
    m[:3, 3] = pos
    return m


def gf_quat(q) -> list[float]:
    return [q.GetReal(), *q.GetImaginary()]


def decompose(m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """4x4 (no shear) -> translation, rotation matrix, scale."""
    s = np.linalg.norm(m[:3, :3], axis=0)
    r = m[:3, :3] / s
    if np.linalg.det(r) < 0:  # a mirror: put it in the scale
        s[0], r[:, 0] = -s[0], -r[:, 0]
    return m[:3, 3].copy(), r, s


def srgb(linear) -> list[float]:
    """Linear RGB (UsdPreviewSurface diffuseColor) -> sRGB, which is what a MuJoCo rgba shows."""
    out = []
    for c in linear:
        c = min(max(float(c), 0.0), 1.0)
        out.append(round(12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055, 4))
    return out


# ----------------------------------------------------------------------------------------------- USD readers
def material_rgba(prim) -> list[float] | None:
    """sRGB rgba of the material bound to a gprim (UsdPreviewSurface or OmniPBR inputs), or its displayColor."""
    mat_prim = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
    if mat_prim:
        for p in Usd.PrimRange(mat_prim.GetPrim()):
            if not p.IsA(UsdShade.Shader):
                continue
            sh = UsdShade.Shader(p)
            vals = {i.GetBaseName(): i.Get() for i in sh.GetInputs()}
            color = vals.get("diffuseColor", vals.get("diffuse_color_constant"))
            if color is not None:
                opacity = vals.get("opacity", vals.get("opacity_constant", 1.0))
                return [*srgb(color), round(float(opacity if opacity is not None else 1.0), 3)]
    dc = UsdGeom.Gprim(prim).GetDisplayColorAttr().Get()
    if dc:
        return [*srgb(dc[0]), 1.0]
    return None


def material_name(prim) -> str | None:
    m = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
    return m.GetPrim().GetName() if m else None


def triangles(mesh: UsdGeom.Mesh) -> np.ndarray:
    counts = np.array(mesh.GetFaceVertexCountsAttr().Get())
    idx = np.array(mesh.GetFaceVertexIndicesAttr().Get())
    tris, k = [], 0
    for c in counts:
        face = idx[k : k + c]
        tris.extend((face[0], face[i], face[i + 1]) for i in range(1, c - 1))  # fan
        k += c
    return np.array(tris, dtype=np.int64)


def write_obj(path: Path, verts: np.ndarray, faces: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        f.write("".join(f"v {x:.7g} {y:.7g} {z:.7g}\n" for x, y, z in verts))
        f.write("".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in faces))


def export_gprim(prim, rel: np.ndarray, out_dir: Path, stem: str, rel_dir: Path) -> dict | None:
    """One gprim -> a geom description in the frame `rel` maps from (rel = body^-1 @ prim, 4x4)."""
    pos, rot, scale = decompose(rel)
    if prim.IsA(UsdGeom.Mesh):
        mesh = UsdGeom.Mesh(prim)
        pts = np.array(mesh.GetPointsAttr().Get(), dtype=np.float64)
        faces = triangles(mesh)
        if len(pts) < 4 or len(faces) == 0:
            return None
        verts = (rel[:3, :3] @ pts.T).T + rel[:3, 3]
        write_obj(out_dir / f"{stem}.obj", verts, faces)
        return {"type": "mesh", "file": str(rel_dir / f"{stem}.obj"), "npts": len(pts)}
    if prim.IsA(UsdGeom.Cube):
        size = UsdGeom.Cube(prim).GetSizeAttr().Get()
        return {
            "type": "box",
            "pos": pos.tolist(),
            "quat": mat_to_quat(rot),
            "size": (np.abs(scale) * size / 2).tolist(),
        }
    if prim.IsA(UsdGeom.Cylinder) or prim.IsA(UsdGeom.Capsule):
        g = UsdGeom.Cylinder(prim) if prim.IsA(UsdGeom.Cylinder) else UsdGeom.Capsule(prim)
        axis = g.GetAxisAttr().Get()
        # MuJoCo cylinders run along their local z: turn the USD axis onto z
        align = {
            "Z": np.eye(3),
            "X": quat_to_mat([math.sqrt(0.5), 0, math.sqrt(0.5), 0]),
            "Y": quat_to_mat([math.sqrt(0.5), -math.sqrt(0.5), 0, 0]),
        }[axis]
        ax = "XYZ".index(axis)
        radial = [i for i in range(3) if i != ax]
        r = g.GetRadiusAttr().Get() * float(np.mean(np.abs(scale[radial])))
        h = g.GetHeightAttr().Get() * abs(scale[ax])
        kind = "cylinder" if prim.IsA(UsdGeom.Cylinder) else "capsule"
        return {"type": kind, "pos": pos.tolist(), "quat": mat_to_quat(rot @ align), "size": [r, h / 2]}
    if prim.IsA(UsdGeom.Sphere):
        r = UsdGeom.Sphere(prim).GetRadiusAttr().Get() * float(np.mean(np.abs(scale)))
        return {"type": "sphere", "pos": pos.tolist(), "quat": [1, 0, 0, 0], "size": [r]}
    print(f"   skipped {prim.GetPath()} ({prim.GetTypeName()})")
    return None


def body_geoms(
    body_prim, body_m, cache, out_dir: Path, rel_dir: Path, prefix: str, stop_at_bodies: bool
) -> list[dict]:
    """All gprims under a body prim (not inside nested rigid bodies), as visual and/or collision geoms."""
    geoms = []
    it = iter(Usd.PrimRange(body_prim, Usd.TraverseInstanceProxies()))
    for p in it:
        if p != body_prim and stop_at_bodies and p.HasAPI(UsdPhysics.RigidBodyAPI):
            it.PruneChildren()
            continue
        if not p.IsA(UsdGeom.Gprim):
            continue
        img = UsdGeom.Imageable(p)
        visible = img.ComputeVisibility() != UsdGeom.Tokens.invisible and img.ComputePurpose() in (
            UsdGeom.Tokens.default_,
            UsdGeom.Tokens.render,
        )
        # the CollisionAPI can sit on the gprim or on an ancestor below the body (lekiwi.usd: the `collisions` Xform)
        coll_prim = next((a for a in ancestors(p, body_prim) if a.HasAPI(UsdPhysics.CollisionAPI)), None)
        collides = (
            coll_prim is not None
            and UsdPhysics.CollisionAPI(coll_prim).GetCollisionEnabledAttr().Get() is not False
        )
        if not visible and not collides:
            continue
        stem = f"{prefix}{len(geoms):03d}_{p.GetName()}"
        g = export_gprim(p, np.linalg.inv(body_m) @ mat(p, cache), out_dir, stem, rel_dir)
        if g is None:
            continue
        g.update(
            name=p.GetName(),
            path=str(p.GetPath()),
            visual=visible,
            collision=collides,
            rgba=material_rgba(p),
            material=material_name(p),
        )
        if collides and coll_prim.HasAPI(UsdPhysics.MeshCollisionAPI):
            g["approximation"] = UsdPhysics.MeshCollisionAPI(coll_prim).GetApproximationAttr().Get()
        geoms.append(g)
    return geoms


def ancestors(prim, stop):
    """prim, its parent, ... up to and including `stop`."""
    while prim and prim.IsValid():
        yield prim
        if prim == stop:
            return
        prim = prim.GetParent()


def mass_props(prim) -> dict | None:
    if not prim.HasAPI(UsdPhysics.MassAPI):
        return None
    ma = UsdPhysics.MassAPI(prim)

    def val(attr):
        v = attr.Get()
        return None if v is None else v

    out = {"mass": val(ma.GetMassAttr())}
    com = val(ma.GetCenterOfMassAttr())
    if com is not None and all(math.isfinite(c) for c in com):
        out["com"] = list(com)
    diag = val(ma.GetDiagonalInertiaAttr())
    if diag is not None and all(math.isfinite(c) for c in diag) and any(c > 0 for c in diag):
        out["diag_inertia"] = list(diag)
        pa = val(ma.GetPrincipalAxesAttr())
        out["principal_quat"] = gf_quat(pa) if pa is not None else [1, 0, 0, 0]
    return out


def joint_info(prim) -> dict:
    j = UsdPhysics.Joint(prim)
    info = {
        "name": prim.GetName(),
        "type": prim.GetTypeName(),
        "body0": [str(t) for t in j.GetBody0Rel().GetTargets()],
        "body1": [str(t) for t in j.GetBody1Rel().GetTargets()],
        "pos0": list(j.GetLocalPos0Attr().Get()),
        "quat0": gf_quat(j.GetLocalRot0Attr().Get()),
        "pos1": list(j.GetLocalPos1Attr().Get()),
        "quat1": gf_quat(j.GetLocalRot1Attr().Get()),
    }
    for cls in (UsdPhysics.RevoluteJoint, UsdPhysics.PrismaticJoint):
        if prim.IsA(cls):
            jj = cls(prim)
            info.update(
                axis=jj.GetAxisAttr().Get() or "X",
                lower=jj.GetLowerLimitAttr().Get(),
                upper=jj.GetUpperLimitAttr().Get(),
            )
            kind = "angular" if cls is UsdPhysics.RevoluteJoint else "linear"
            if prim.HasAPI(UsdPhysics.DriveAPI, kind):
                d = UsdPhysics.DriveAPI(prim, kind)
                info["drive"] = {
                    "stiffness": d.GetStiffnessAttr().Get(),
                    "damping": d.GetDampingAttr().Get(),
                    "max_force": d.GetMaxForceAttr().Get(),
                    "target": d.GetTargetPositionAttr().Get(),
                }
    return info


# ----------------------------------------------------------------------------------------------- robot
def export_robot(root: Path, out: Path) -> dict:
    stage = Usd.Stage.Open(str(root / "leisaac/assets/robots/lekiwi.usd"))
    cache = UsdGeom.XformCache()
    links = {}
    for name in ROBOT_LINKS:
        prim = stage.GetPrimAtPath(f"/LeKiwi/{name}")
        m = mat(prim, cache)
        geoms = (
            []
            if name == "gripper"
            else body_geoms(prim, m, cache, out / "lekiwi", Path("lekiwi"), f"{name}_", True)
        )
        links[name] = {"world": m.tolist(), "inertial": mass_props(prim), "geoms": geoms}
        print(f"  link {name:11s} geoms={len(geoms):3d} mass={links[name]['inertial']['mass']:.3f}")
    joints = {}
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Joint):
            info = joint_info(prim)
            if info["name"] in ARM_JOINTS or info["name"].startswith("fix_"):
                joints[info["name"]] = info
    # The authored link poses must agree with the joint frames at q = 0: child = parent @ T0 @ T1^-1.
    for name, j in joints.items():
        parent = np.array(links[j["body0"][0].split("/")[-1]]["world"])
        child = np.array(links[j["body1"][0].split("/")[-1]]["world"])
        pred = parent @ tf(j["pos0"], j["quat0"]) @ np.linalg.inv(tf(j["pos1"], j["quat1"]))
        err_p = np.linalg.norm(pred[:3, 3] - child[:3, 3])
        err_r = np.degrees(np.arccos(np.clip((np.trace(pred[:3, :3].T @ child[:3, :3]) - 1) / 2, -1, 1)))
        print(f"  joint {name:16s} frame check: {err_p * 1e3:.3f} mm, {err_r:.3f} deg")
        j["frame_check_mm_deg"] = [err_p * 1e3, err_r]
    materials = sorted({g["material"] for link in links.values() for g in link["geoms"] if g.get("material")})
    print("  robot materials:", materials)
    return {"links": links, "joints": joints, "materials": materials}


def parse_pose(el) -> np.ndarray:
    pos = [float(v) for v in el.get("pos", "0 0 0").split()]
    quat = [float(v) for v in el.get("quat", "1 0 0 0").split()]
    return tf(pos, quat)


def rpy_mat(r, p, y) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def export_mount(root: Path) -> dict:
    """Pose of the ParaFlex MJCF `gripper` body (= URDF gripper_link) in the lekiwi `gripper` body, as Isaac built it."""
    stage = Usd.Stage.Open(str(root / "outputs/assets/lekiwi_paraflex/lekiwi_paraflex_soft.usd"))
    usd = {}
    for side in ("left", "right"):
        info = joint_info(
            stage.GetPrimAtPath(f"/LeKiwi/joints/paraflex_{side}_jaw")
            if stage.GetPrimAtPath(f"/LeKiwi/joints/paraflex_{side}_jaw")
            else next(
                p
                for p in stage.Traverse()
                if p.GetName() == f"paraflex_{side}_jaw" and p.IsA(UsdPhysics.Joint)
            )
        )
        usd[side] = tf(info["pos0"], info["quat0"]) @ np.linalg.inv(tf(info["pos1"], info["quat1"]))
    tree = ET.parse(root / "third_party/paraflex-gripper/simulation/so101_paraflex.xml")
    bodies = {b.get("name"): b for b in tree.iter("body")}
    mj = {side: parse_pose(bodies[f"paraflex_{side}_jaw"]) for side in ("left", "right")}
    mount = usd["left"] @ np.linalg.inv(mj["left"])
    check = mount @ mj["right"]
    err_right = np.linalg.norm(check[:3, 3] - usd["right"][:3, 3])
    rot_right = np.degrees(
        np.arccos(np.clip((np.trace(check[:3, :3].T @ usd["right"][:3, :3]) - 1) / 2, -1, 1))
    )
    # the wrist camera of the robot .json (in the lekiwi gripper frame) against the URDF camera through the mount
    robot_json = json.loads((root / "outputs/assets/lekiwi_paraflex/lekiwi_paraflex_soft.json").read_text())
    urdf = ET.parse(root / "third_party/paraflex-gripper/simulation/so101_paraflex.urdf")
    cam_joint = next(j for j in urdf.iter("joint") if j.get("name") == "paraflex_wrist_camera_joint")
    o = cam_joint.find("origin")
    cam_urdf = np.eye(4)
    cam_urdf[:3, :3] = rpy_mat(*[float(v) for v in o.get("rpy").split()])
    cam_urdf[:3, 3] = [float(v) for v in o.get("xyz").split()]
    cam_pred = mount @ cam_urdf
    cj = robot_json["wrist_camera_ros"]
    cam_json = tf(cj["pos"], cj["quat_wxyz"])
    err_cam = np.linalg.norm(cam_pred[:3, 3] - cam_json[:3, 3])
    rot_cam = np.degrees(np.arccos(np.clip((np.trace(cam_pred[:3, :3].T @ cam_json[:3, :3]) - 1) / 2, -1, 1)))
    print(
        f"  mount: right jaw check {err_right * 1e3:.3f} mm / {rot_right:.3f} deg; "
        f"wrist camera vs robot json {err_cam * 1e3:.3f} mm / {rot_cam:.3f} deg"
    )
    return {
        "pos": mount[:3, 3].tolist(),
        "quat": mat_to_quat(mount[:3, :3]),
        "check_right_jaw_mm_deg": [err_right * 1e3, rot_right],
        "check_camera_mm_deg": [err_cam * 1e3, rot_cam],
        "robot_json": robot_json,
    }


# ----------------------------------------------------------------------------------------------- objects
def export_object(name: str, usd_path: Path, out: Path) -> dict:
    stage = Usd.Stage.Open(str(usd_path))
    cache = UsdGeom.XformCache()
    root = stage.GetDefaultPrim()
    root_m = mat(root, cache)
    rigid = [p for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    bodies = []
    for prim in rigid or [root]:
        m = mat(prim, cache)
        rel_root = np.linalg.inv(root_m) @ m
        pos, rot, _ = decompose(rel_root)
        geoms = body_geoms(
            prim,
            m,
            cache,
            out / "objects" / name,
            Path("objects") / name,
            f"{prim.GetName()}_",
            stop_at_bodies=True,
        )
        bodies.append(
            {
                "name": prim.GetName(),
                "path": str(prim.GetPath()),
                "pos": pos.tolist(),
                "quat": mat_to_quat(rot),
                "geoms": geoms,
                "inertial": mass_props(prim),
                "kinematic": bool(
                    prim.HasAPI(UsdPhysics.RigidBodyAPI)
                    and UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Get()
                ),
            }
        )
    joints = [joint_info(p) for p in Usd.PrimRange(root) if p.IsA(UsdPhysics.Joint)]
    ncol = sum(g["collision"] for b in bodies for g in b["geoms"])
    print(
        f"  object {name:22s} bodies={len(bodies)} geoms={sum(len(b['geoms']) for b in bodies)} "
        f"(collision {ncol}) joints={len(joints)}"
    )
    return {"usd": str(usd_path), "bodies": bodies, "joints": joints}


def copy_paraflex_src(root: Path, dst: Path) -> None:
    """The ParaFlex MuJoCo model of the package (third_party/paraflex-gripper, Apache-2.0) -> assets/paraflex_src:
    its MJCF (as so101_paraflex.source.xml), the SO-101 and ParaFlex meshes, LICENSE, NOTICE, SOURCE_COMMIT.txt.
    Copied, not committed: the repository's .gitignore excludes *.stl and *.xml."""
    src = root / "third_party" / "paraflex-gripper"
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("LICENSE", "NOTICE", "SOURCE_COMMIT.txt"):
        shutil.copy2(src / name, dst / name)
    shutil.copy2(src / "simulation" / "so101_paraflex.xml", dst / "so101_paraflex.source.xml")
    for sub in ("so101", "paraflex"):
        shutil.copytree(src / "simulation" / "assets" / sub, dst / sub, dirs_exist_ok=True)
    print(f"  copied the ParaFlex model to {dst}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--isaac-root", type=Path, default=Path("~/paraflex_ref/lekiwi_paraflex_newenv").expanduser()
    )
    ap.add_argument("--out", type=Path, default=HERE / "assets" / "generated")
    args = ap.parse_args()
    root, out = args.isaac_root.expanduser().resolve(), args.out
    out.mkdir(parents=True, exist_ok=True)
    print("ParaFlex MuJoCo model (third_party/paraflex-gripper)")
    copy_paraflex_src(root, HERE / "assets" / "paraflex_src")
    print("robot (lekiwi.usd)")
    manifest = {"isaac_root": str(root), "robot": export_robot(root, out)}
    print("ParaFlex mount (lekiwi_paraflex_soft.usd)")
    manifest["mount"] = export_mount(root)
    print("objects (every USD named by a config)")
    manifest["objects"] = {}
    for rel in config_usds(root):
        if not (root / rel).exists():
            print(f"  missing in the package, skipped: {rel}")
            continue
        manifest["objects"][rel] = export_object(Path(rel).stem, root / rel, out)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"wrote {out / 'manifest.json'}")


if __name__ == "__main__":
    main()
