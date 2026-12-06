# body.stl: change notice

This simulation mesh is a modified version of upstream work, distributed
under the Apache License 2.0 (section 4(b)). The changes were made by the
ParaFlex Gripper contributors.

## Sources

| Project | Upstream file | Revision | License |
|---|---|---|---|
| Norma Core, Parallel Jaw Gripper | [`STL/individual/Gripper_Base.stl`](https://github.com/norma-core/norma-core/blob/0d17bb300d712eeb5437d41ddb95ce380b5384e6/hardware/pgripper/STL/individual/Gripper_Base.stl) | `0d17bb300d712eeb5437d41ddb95ce380b5384e6` | [Apache-2.0](https://github.com/norma-core/norma-core/blob/0d17bb300d712eeb5437d41ddb95ce380b5384e6/hardware/pgripper/LICENSE) (scoped to `hardware/pgripper/`) |

## Modifications

The design changes are those of [`STL/paraflex-body.stl`](../../../STL/paraflex-body.stl.changes.md).

## Simulation export

Exported by [`simulation/tools/export_meshes.py`](../../tools/export_meshes.py)
from the `paraflex_body` object in `BLEND/paraflex-gripper.blend`:

- Placed in the ParaFlex assembly frame (millimetres, jaws fully open).
- Merged duplicate vertices, triangulated, and recalculated the normals so
  the mesh is closed and outward-facing for physics engines.
