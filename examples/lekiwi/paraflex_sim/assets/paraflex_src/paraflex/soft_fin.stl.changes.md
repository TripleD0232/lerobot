# soft_fin.stl: change notice

This simulation mesh is a modified version of upstream work, distributed
under the Apache License 2.0 (section 4(b)). The changes were made by the
ParaFlex Gripper contributors.

## Sources

| Project | Upstream file | Revision | License |
|---|---|---|---|
| XLeRobot | [`hardware/SO101_soft_fin.stl`](https://github.com/Vector-Wangel/XLeRobot/blob/b017b5e6354bd9f61f4247a920c72622ca0aade0/hardware/SO101_soft_fin.stl) | `b017b5e6354bd9f61f4247a920c72622ca0aade0` | [Apache-2.0](https://github.com/Vector-Wangel/XLeRobot/blob/b017b5e6354bd9f61f4247a920c72622ca0aade0/LICENSE) |

## Modifications

The design changes are those of [`STL/soft_fin.stl`](../../../STL/soft_fin.stl.changes.md).

## Simulation export

Exported by [`simulation/tools/export_meshes.py`](../../tools/export_meshes.py)
from the `soft_fin` object in `BLEND/paraflex-gripper.blend`:

- Placed in the ParaFlex assembly frame (millimetres, jaws fully open).
- Merged duplicate vertices, triangulated, and recalculated the normals so
  the mesh is closed and outward-facing for physics engines.
