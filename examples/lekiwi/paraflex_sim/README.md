# LeKiwi + ParaFlex in MuJoCo (port of the Isaac Sim `new_env` scene)

A MuJoCo port of the Isaac Sim task `LeIsaac-LeKiwi-NewEnv-ParaFlex-v0`. Source of truth: the package
`~/claude/suite_pkg/lekiwi_paraflex_newenv` on the Brev instance `paraflex-isaacsim` (built 2026-12-06 19:27 CST; every
file the port reads has the MD5 of its `MANIFEST.txt`). It has the LeKiwi base, the SO-ARM100 arm of `lekiwi.usd`, the
ParaFlex gripper with Fin Ray soft fins, the front and wrist cameras, and two scenes, each with its tasks:

| Scene | Configs | Contents |
|---|---|---|
| real set (`scene_real.yaml`) | `real_grab_cube`, `real_grab_screw_m3x6/_m3x10`, `real_pick_tool_phillips/_slotted` | cube, pen cup, mini drawers, two screwdrivers, M3x6 / M3x10 screws; tasks of `jjjff/paraflex-seperate` |
| final scene (`scene_final.yaml`, newest) | `final_marker_red/_blue/_blue_b`, `final_screw`, `final_tool_cutter/_cutter_b/_phillips/_slotted` | blue-grey mat, grey backdrop with its sweep, black side partitions, green and blue boxes, white tin with pens, cutter, red and blue markers, two screwdrivers, two M5x40 screws; grab tasks of `jjjff/lekiwi-all` |

No scissors in either. Actions and observations use the units of the real LeKiwi client, so models trained on the
real sets run unchanged.

## Files

| File | What |
|---|---|
| `export_usd.py` | Reads the Isaac project (USD) once and writes `assets/generated/` (OBJ meshes + `manifest.json`). Needs `usd-core`. |
| `build_scene.py` | Composes `assets/<config>.xml` from the manifest, the ParaFlex MJCF and a config. `ParaFlexLeKiwiSim` runs it when the XML is missing. |
| `paraflex_env.py` | `ParaFlexLeKiwiSim`: reset / step / observation in dataset units, servo models, judge of the Isaac task. |
| `paraflex_config.py` | YAML loader (the Isaac `base:` merge rules), offset sets of `real_sim.py`, unit maps. |
| `eval_smolvla.py` | Offline check (real frames -> policy), replay check (real actions -> sim), closed loop. |
| `nav_box.py` | Navigation: drive to the front of the green or blue box by visual servoing (see below). |
| `nav_object.py` | Navigation to any of the 10 objects of the arena: containers to their place-ready pose, the others to where the real robot grasped them (see below). |
| `arena.py` | Layouts of the closed arena (`configs/arena_final.yaml`, MuJoCo only): objects along the walls, robot in the middle. |
| `view.py` | Viewer window for any config, optional base driving. |
| `configs/` | The Isaac configs (`configs/new_env/*.yaml`), unchanged, plus `arena_final.yaml` (MuJoCo only, not on Brev). |
| `assets/paraflex_src/` | The ParaFlex MuJoCo model and meshes (FrederikHasecke/paraflex-gripper, Apache-2.0, see its `LICENSE`, `NOTICE`), copied from the Isaac package by `export_usd.py`. |
| `assets/generated/`, `assets/paraflex_src/` | Committed as written by `export_usd.py` (about 325 MB, meshes in Git LFS, `assets/.gitattributes`): `git lfs pull` after the clone is enough to run the sim. The LeKiwi meshes come from LeIsaac (Apache-2.0, `generated/LICENSE.leisaac`). |

## Setup

```bash
# 0. the exported assets are in the repository (Git LFS): fetch them
git lfs install && git lfs pull --include "examples/lekiwi/paraflex_sim/assets/**"
# 1. only to re-export them (Isaac scene changed): copy the Isaac package from the Brev instance
#    (read only there; another worker uses its GPU) and export it
rsync -a --delete --exclude new_env_runs --exclude outputs/real_lekiwi_all \
    paraflex-isaacsim:claude/suite_pkg/lekiwi_paraflex_newenv/ ~/paraflex_ref/lekiwi_paraflex_newenv/
uv venv ~/paraflex_ref/.venv-usd --python 3.12 && VIRTUAL_ENV=~/paraflex_ref/.venv-usd uv pip install usd-core numpy
~/paraflex_ref/.venv-usd/bin/python examples/lekiwi/paraflex_sim/export_usd.py --isaac-root ~/paraflex_ref/lekiwi_paraflex_newenv
# 2. the scene (also done on first use)
python examples/lekiwi/paraflex_sim/build_scene.py --config real_grab_cube.yaml
# 3. WSL: render on the NVIDIA GPU (without it Mesa falls back to llvmpipe once lerobot is imported: 6x slower)
export MUJOCO_GL=egl MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
python -m pytest examples/lekiwi/paraflex_sim/tests -q
```

## Use

```bash
cd examples/lekiwi/paraflex_sim
export MUJOCO_GL=egl MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
python view.py                                           # viewer window (first frame after ~15 s), Ctrl+C to quit
python view.py --config scene_final.yaml                 # the newest scene, fixed layout (as Isaac's run.py check)
python view.py --config final_marker_red.yaml --seed 3   # a task of the final scene: the target gets a sampled pose
python view.py --config real_pick_tool_phillips.yaml --seed 3 --base 0.05 0 15   # another task, base driving
python eval_smolvla.py --episodes 1 --tasks cube --view  # watch SmolVLA: viewer + front | wrist insets at the bottom
rerun --web-viewer &                                     # Rerun, as --display_data on the real robot; open http://localhost:9090
python eval_smolvla.py --episodes 1 --tasks cube --display   # (WSL: Rerun's native viewer cannot start, use the web one)
python eval_smolvla.py --episodes 5 --tasks cube --video-dir out   # an mp4 per episode: front | wrist with the status
```

```python
from paraflex_env import ParaFlexLeKiwiSim

# configs: real_grab_cube.yaml, real_grab_screw_m3x6.yaml, real_grab_screw_m3x10.yaml,
#          real_pick_tool_phillips.yaml, real_pick_tool_slotted.yaml
with ParaFlexLeKiwiSim("real_grab_cube.yaml") as sim:
    obs = sim.reset(seed=0)  # robot at robot.pose, arm at the real rest pose, target sampled
    obs = sim.step({"arm_gripper.pos": 100.0, "x.vel": 0.1, "theta.vel": 30.0})  # missing keys hold
    sim.task_status()  # judge of the Isaac task + a looser "lifted and held"
```

- `arm_*.pos`: degrees of the real arm calibration. Sim joint = dataset angle - offset set C (`export.offset_set`).
- `arm_gripper.pos`: 0 (closed) .. 100 (open) -> jaw opening -1.7 .. 25 mm (the Isaac map).
- `x.vel`, `y.vel`, `theta.vel`: robot frame, forward m/s, left m/s, counter-clockwise deg/s (LeKiwi client).
- `front`, `wrist`: RGB 480 x 640 after a JPEG round trip (the wrist image is landscape, as stored in the dataset).
- Base: planar joints `base_x`, `base_y`, `base_theta` (world frame) with velocity drives, as in `lekiwi.usd`; no wheel
  physics. `sim.base_pose`, `sim.set_base_pose()`. The room has a floor of 8 x 8 m and one back wall centred at
  y = 0.48 m (face at 0.4675); the final scene adds the side partitions at x = +-0.56 m (y -0.45 .. 0.4675, 0.6 m high).

## Navigation: drive to a box (`nav_box.py`)

```bash
python nav_box.py --mode vision --episodes 10 --boxes green_box blue_box --output out/nav.json
python nav_box.py --mode vision --episodes 1 --view                     # watch it (front image inset)
python nav_box.py --mode privileged --episodes 20                       # controller on the true box pose
```

- **Goal** ("in front of the box"): the place-ready pose of the Isaac final tasks (`random.robot_frame` of the boxes in
  `final_screw.yaml`, `final_tool_*.yaml`, from the real place episodes): box centre 0.28-0.40 m forward, +-0.15 m
  right, yaw +-10 deg, rectangle >= 0.22 m from the robot centre, half its outline in the front image; plus no robot
  contact on the way. The controller aims at 0.35 m / 0 / 0 deg (the fin tips are 8 cm from the box there).
- **Scene** (default `--config arena_final.yaml`): the user's closed arena, 1.8 x 1.8 m inside four black walls
  (0.6 m high [P]), with every object of the final scene placed along a wall by `arena.py`: containers (boxes, tin)
  against the wall, the others 5-12 cm off it [P], each long side parallel to its wall; every object keeps a clear
  approach corridor (robot circle from 0.55 m to its stop pose), so the robot, starting within +-0.25 m of the centre
  at any heading, needs no obstacle avoidance. `--config scene_final.yaml` keeps the open room of the Isaac final
  scene (boxes in their `final_objects.yaml` ranges, loose objects parked, start 0.9-1.8 m back, heading +-60 deg).
  The base floats 3 mm above the floor, so anything on the floor is an obstacle.
- **Perception** (front camera only): HSV mask of the box colour without the robot's own pixels, the box pose from the
  silhouette of its known shape, and its yaw from the bottom edge back-projected onto the floor while that edge is in
  the image (box centre beyond ~0.43 m). Calibrated camera: the Isaac front camera.
- **Control**: search (turn), approach to a stand-off 0.55 m from the box along its normal (facing the box while far,
  squaring up near it), then straight in on wheel odometry (the box's bottom edge leaves the image). The sim base does
  not slip, which flatters the last 20 cm.
- **Travel pose**: at the arm's rest pose the fins fill 69 % of the sim front image (53 % of its lower half; the sim
  gripper sits ~5 cm nearer to the lens than the real one), so the episode folds the arm into `TRAVEL_POSE` (elbow
  and wrist folded up, 1 % of the image) for the drive and unfolds it back to rest at the stop (1.5 s each way). The
  real robot can drive either way; its rest pose hides only the top-right corner.

## Navigation: drive to any object (`nav_object.py`)

```bash
python nav_object.py --mode oracle --episodes 10 --output out/nav_objects.json          # all 10 objects
python nav_object.py --mode oracle --targets cutter m5x40_screw_a --episodes 1 --video-dir out/videos --video-overview
python nav_object.py --mode privileged --episodes 10 --odo-error 0.03                   # controller only, 3 % odometry error
```

- **Stops** (`arena.TARGETS`, the one source for the layout sampler, the controller and the judge): a reference point
  straight ahead of the robot centre, the robot facing the wall the object stands at.
  - Containers (green box, blue box, white tin `mesh_pen_cup`): the box centre at 0.35 m; success = the Isaac
    place-ready region as in `nav_box.py` (yaw +-10 deg, the tin +-30 deg).
  - Objects to be grasped: the grasp point (the `grasp_offset` of the configs) at the median distance of the real
    grasps; success = the grasp point inside the p10..p90 of the gripper point at the close of the real grab episodes
    of `jjjff/lekiwi-all` (rev a18a839, forward kinematics of the command, offset set C):

    | category | real grasps | aim (forward) | region forward / right (cm) |
    |---|---|---|---|
    | screw (either M5 counts: a detector cannot tell them apart) | 21 | 24.6 cm | 21.1..31.7 / -6.2..5.8 |
    | marker (red, blue) | 24 | 26.2 cm | 21.7..32.4 / -3.7..7.4 |
    | tool (phillips, slotted, cutter) | 19 | 27.7 cm | 23.3..34.3 / -10.6..4.3 |

    The heading at the stop is reported, not judged: the real data says nothing about it. The stand-off (last camera
    fix) is 0.45 m for these (0.55 m for containers): the floor is in the front image only beyond 0.345 m.
- **Oracle perception** (`--mode oracle`): MuJoCo's segmentation of the front image stands in for a trained detector:
  one mask per class, no part ids, nothing below the configs' `seen_at_reset` pixel floors (20 px screws, 200 px the
  rest). Position: containers by the silhouette fit of `nav_box.py` with the class footprint; the others by the mean
  of their mask back-projected to half the class height (the middle of the object, not its grasp point). Heading:
  the foot of the black wall behind the target (`wall_lines`: per column the lowest dark-to-floor edge on pixels that
  are neither robot nor object, back-projected onto the floor, RANSAC), else a container's own edge yaw;
  `YawGate` holds the heading through jumps of more than 30 deg (box-edge flips, the other wall at a corner) unless
  they last 5 frames. A container edge more than 30 deg off the wall line is dropped as a flip.
- **Wall line alone** (robot set on a grid in front of each wall, 0.40-0.90 m, +-30 deg, 3 layouts): median error
  0.05 deg and 2 mm. Where an object hides the wall foot, the edge of its top against the black wall looks like a
  wall line farther away; the object pixels of the detector masks remove those columns.

## What is ported and what is MuJoCo's own

Ported from Isaac: the meshes and joint frames of `lekiwi.usd` (so offset set C, `arm_start` and the joint limits of
the configs keep their meaning), the ParaFlex mount on the wrist roll link (from the jaw joint frames of
`lekiwi_paraflex_soft.usd`), the camera poses and fields of view, the root height (0.03594 m), object meshes /
collision shapes / masses / colours, the colours of the spawned robot (white arm and gripper, black base), the planar
base, the servo rate limit and cap of the gripper (`robot.servo`), the judge (`pick.py` `held()`).

MuJoCo's own: the jaw actuator and Fin Ray fins of the ParaFlex MJCF (`solmix="100"` -> `priority="1"`: MuJoCo 4 has no
solmix), the STS3215 arm actuators of that MJCF with gravity compensation (Isaac turns the arm's gravity off), 600 Hz
physics, a 5-frame dead time on the arm command and no extra gripper dead time (both fitted by replaying real
episodes, below), headlight + one directional light in place of the dome and softbox (levels fitted to the Isaac
renders of the final scene).

## Checks (2026-12-06)

| Check | Result |
|---|---|
| ParaFlex MJCF under MuJoCo 4.1 (`check_models.py` of the source) | squeeze 6.4-6.6 N on the 30 mm box, lifts 1 kg, drops 1.5 kg: the README values |
| Mount (`export_usd.py`) | right jaw within 0.23 mm, wrist camera within 0.28 mm / 0.16 deg of the Isaac robot json |
| Reset state | `[-4.70, -103.78, 96.44, 77.62, 8.83]` deg, gripper 2.02 %: the real rest pose of `paraflex.yaml` |
| FK of the real close commands (32 cube episodes) | gripper point 3.53 cm above the floor (p10-p90 2.67-4.60); Isaac: 3.33 (2.49-4.40) |
| Replay of real actions, 12 episodes | arm error 0.5 / 1.5 / 2.3 / 1.2 / 0.4 deg (pan .. roll) with the 5-frame delay; 1.1 / 6.2 / 4.9 / 2.9 / 1.1 without |
| Replay of real cube grasps, cube placed under the close point | 4/6 lifted; hold reading 5.0 % (real 7.3 %) |
| Base (`CONTROL.md`) | 0.05 m/s for 1 s -> 49.6 mm (Isaac 49.4), 17.19 deg/s for 1 s -> 17.19 deg, heading and read-back correct |
| SmolVLA on real frames (6 episodes, 58 chunks of 50) | action error 0.5-2.8 deg, gripper 1.6 % (hold-the-state baseline 4-36 deg) |
| SmolVLA closed loop (`jjjff/smolvla_paraflex_unfrozen`, 15 s per episode; before the wall / lighting fix) | wrist 70 deg: cube 1/5 lifted and held, screw 0/5, tool 0/1 (run stopped on a layout error, fixed); wrist 85 deg: 0/15. Isaac judge 0 everywhere. The first close is commanded 12-15 cm above the floor in most episodes (real cube closes: 2.7-4.6 cm) |
| Speed (RTX 4060 laptop, WSL) | per step: physics 7 ms, front + wrist rendering 256 ms (GPU ~23 % busy: OpenGL -> D3D12 translation on the CPU and synchronous readback), SmolVLA 864 ms per 50-action chunk (13.4 k kernel launches, 167 ms of GPU kernels) |
| Final scene against the Isaac renders of the same fixed layout (`new_env_runs/m3/final_scene`) | same layout in overview, front and wrist; objects move < 0.4 mm in 1 s; brightness of floor / backdrop patches log-ratio rms 0.11 (backdrop ~13 % darker) |
| The 8 `final_*` task configs | build, reset and settle (other objects < 0.4 mm) |
| `nav_box.py`, privileged (true box pose), 20 + 20 episodes | 40/40, no contact, median 8 s, error 0.1 cm / 0.2 cm / 0.3 deg |
| `nav_box.py`, vision, 33 episodes (run stopped early) | 29/33 success (green 14/16, blue 15/17), 31/33 ended in the goal region; successes median 8.2 s, error 0.9 cm / 0.2 cm / 0.3 deg (max 1.3 cm, 2.0 deg). Failures: 4 touched a side partition (2 of them still parked in the goal, 2 stuck until the 40 s timeout, one after a 90 deg yaw flip of the estimate) |
| `nav_box.py` in the arena (`arena_final.yaml`, 10 cm near clip, travel pose), privileged 10 + 10 / vision 5 + 5 | privileged 20/20 without the travel pose and 10/10 with it, no contact; vision 9/10 (green 4/5, blue 5/5), all 10 ended in the goal region, no wrong box; successes median 11 s including 3.4 s of arm folding, error median 0.7 cm / 0.2 cm / 0.3 deg (max 1.0 cm, 0.4 deg). The failure touched a side wall on the way (yaw estimate off by 23 deg on average in that episode) |
| `nav_object.py`, privileged, 10 objects x 10 (and again with 3 % odometry scale error) | 100/100 and 100/100, no contact; stops within 0.4 cm and 0.5 deg of the aim |
| `nav_object.py`, oracle (segmentation as detector) | Development runs, 10 objects x 10, code changed between batches: 99/100, no contact. Fixes found there: the wire-mesh tin's lattice mask filled to its hull; dark markers and the cutter lying at the wall gave false wall lines (object pixels now excluded on both sides of the edge, the line must lie behind the target); the image renderers' 4x multisampling blended segmentation ids at edges into scattered pixels of out-of-view objects (one phillips episode drove to the wrong place; `segment()` now renders without multisampling, which also fixes `visible_px`). Final code, 10 objects x 3: 30/30, no contact, median 9-19 s per episode, final yaw within 0.8 deg. Containers stop at 0.34-0.35 m (the tin 0.32-0.34: the box-shaped fit of a round tin reads it 2 cm far); graspables: the grasp point inside the real-grasp region every time, the object middle aimed at instead of the grasp point puts it up to 2 cm (screwdrivers) / 4 cm (cutter) sideways; 4 of 6 screw episodes went to the other M5 screw (counted) |

**Camera near clip (fixed 2026-12-06 late):** until then the cameras clipped at MuJoCo's relative default
(`znear x model extent`: 45 mm in the real-set scenes, 41 mm in the final scene, 19 mm in the arena) instead of
Isaac's 10 mm (`clipping_range=(0.01, 50.0)`), which cut the fins and jaws near both lenses out of the images. Results
above that use images were taken with that clipping: the SmolVLA closed loop and the wrist-FOV fit (both cameras),
the open-room `nav_box.py` runs (front camera; the clipped fins hid less of the box). Rerun them before relying on
their numbers.

## Known gaps

- Final scene: the place half of the tasks (`final_tasks.py`: release into the tin / box, its judge) and the
  sampler rules of `final_common.yaml` (optional objects `random.present`, pens put back into the tin, the robot box,
  the container in front of the robot) are not ported; the target gets a pose in its reach region, the other objects
  stay at their config poses. The arm casts a hard shadow (one directional light) where Isaac's softbox gives a soft one.

- Front camera: with the same joint state the gripper looks about 1.5 x larger (closer) than in the real front image.
  The Isaac renders show the same; the kinematics agree with Isaac within 2 mm, so this comes from the Isaac robot
  (SO-ARM100 links of `lekiwi.usd`, the CAD camera pose), not from the port.
- Wrist camera: 70 deg vertical FOV is the placeholder of `paraflex.yaml` ("the real lens is not fitted yet"). A fit
  of the FOV alone to the real fin silhouette peaks at 85 deg with IoU 0.33 (0.27 at 70 deg): the real fins span about
  twice the height, so the pose or the lens distortion differs too. `wrist_fovy_deg=85` is available, 70 is the default.
- The gripper holds the cube at 5.0 % where the real one reads 7.3-8.6 %: the MJCF jaw squeezes harder than the real
  servo (Isaac fitted its PhysX force limit to 8.6 %; not tuned here). It also opens slower: 50 % is crossed 14 frames
  after the command, 10 on the real robot; the servo rate limit (100 %/s) does not change that, the jaw's own reflected
  rotor inertia and damping do.
- The Isaac judge needs the arm back within 0.1 rad of `robot.arm_start`; real episodes end at their own rest pose
  (pan spread about +-10 deg), so `task_status()` also reports `lift_success` (lifted and held, anywhere).
- The target sampler uses the reach region of the configs and the rendered visibility rule (`seen_at_reset`), but not
  the grasp-plan check and the min-gap rules of the Isaac sampler; the other objects stay at their fixed poses.
- No textures: flat floor colour, plain walls; MuJoCo's rasteriser has no reflections (the steel looks flat grey).
- Rendering: about 100 ms per camera on an RTX 4060 laptop GPU through WSL's D3D12 layer (57 ms without shadows).
