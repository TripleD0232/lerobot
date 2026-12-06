# camera_mount.stl: change notice

This simulation mesh is a modified version of upstream work, distributed
under the Apache License 2.0 (section 4(b)). The changes were made by the
ParaFlex Gripper contributors.

## Sources

| Project | Upstream file | Revision | License |
|---|---|---|---|
| SO-100 / SO-101 (The Robot Studio) | [`Optional/SO101_Wrist_Cam_Hex-Nut_Mount_32x32_UVC_Module/stl/SO-ARM101_camera_wrist_mount.stl`](https://github.com/TheRobotStudio/SO-ARM100/blob/a758567c3978dfeefe282ede0500085a48fe8f78/Optional/SO101_Wrist_Cam_Hex-Nut_Mount_32x32_UVC_Module/stl/SO-ARM101_camera_wrist_mount.stl) | `a758567c3978dfeefe282ede0500085a48fe8f78` | [Apache-2.0](https://github.com/TheRobotStudio/SO-ARM100/blob/a758567c3978dfeefe282ede0500085a48fe8f78/LICENSE) |

## Modifications

The mount geometry is unchanged from upstream, as in [`STL/SO-ARM101_camera_wrist_mount.stl`](../../../STL/SO-ARM101_camera_wrist_mount.stl.changes.md); only the export steps below apply.

## Simulation export

Exported by [`simulation/tools/export_meshes.py`](../../tools/export_meshes.py)
from the `SO-ARM101_camera_wrist_mount` object in `BLEND/paraflex-gripper.blend`:

- Placed in the ParaFlex assembly frame (millimetres) where it mounts on the
  gripper body. The rigid transform from the upstream file is written to
  `camera_mount_pose.json`.
- Merged duplicate vertices, triangulated, and recalculated the normals so
  the mesh is closed and outward-facing for physics engines.
