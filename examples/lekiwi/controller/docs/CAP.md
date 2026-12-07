# Code-as-policy (CaP) controller

Controller `cap`, mission `cap_sort`. A language model writes one short Python program per turn;
the program calls the robot's tools; what it printed, its errors, a summary of its tool calls and a
fresh observation are the next turn's input. Built after CaP-X (https://github.com/capgym/cap-x)
and PhysCaP (https://github.com/physcap/physcap): tool docstrings are the API doc, prompts are
plain-text files, the multi-turn reply is a keyword plus code. No visual differencing between turns.

Status: **milestone 1** - runs end to end in the dummy environment and in the paraflex sim with a
*scripted* model (tests/test_cap.py). Not run with a real model yet, not run on the real robot.
The sim/dummy detector is an oracle (ground truth): a pass says nothing about a real detector or model.

## Pieces

| File | What |
|---|---|
| `src/lekiwi_control/cap/tools.py` | `LekiwiTools`: the tools and their docstrings (the API doc the model reads). `api_doc()` renders them, filling numbers from config. |
| `src/lekiwi_control/controllers/cap_controller.py` | The turn loop, the tool implementations, the VLA guard, observation, logging. A `ScriptController` subclass: same queue / stop / time-limit plumbing. |
| `src/lekiwi_control/cap/sandbox.py` | Runs a program in a worker thread: persistent namespace, captured `print`, import allow-list, per-program time limit, stop flag (abort that `except Exception` cannot swallow). |
| `src/lekiwi_control/cap/llm.py` | `ScriptedLlm` (offline), `OpenRouterLlm` (stdlib HTTP, OpenAI chat format), `parse_reply`. |
| `src/lekiwi_control/cap/memory.py` | Structured memory: `progress`, `holding`, `pose`, `last_detections` (tools) + `agent`, `notes` (model). |
| `src/lekiwi_control/cap/prompts.py` | Loads `configs/cap/prompts/` and fills placeholders from the seat table, categories and config. |
| `src/lekiwi_control/cap/world.py` | Dummy 2D world; paraflex ground truth; `oracle_detect` through the camera model. |
| `configs/cap/prompts/` | Every prompt as text (see its README). |
| `configs/cap/fake_replies_example.yaml` | Scripted replies for offline runs and tests. |

## Tools (what the model can call)

| Tool | Does | Enforced in code |
|---|---|---|
| `move_forward(distance_m)` | `drive` skill: straight along the heading by odometry | -0.30 .. 1.0 m per call (`cap.max_backward_m` / `max_forward_m`); keep-in circle |
| `rotate(angle_deg)` | `turn` skill: in place, relative | +-180 deg |
| `get_pose()` | odometry pose | |
| `detect_obs(camera="front")` | label, category, kind (item / container), bearing, distance, conf, box | front only for now; raises `ToolError` where there is no detector (real robot, until ours exists) |
| `inference_vla(sentence)` | one VLA pick or place, arm to home before and folded after | sentence must be one of the 6 of `configs/categories.yaml`; pick needs an empty gripper, place needs the held category's container; a fresh detection of the target must be within `cap.guard` of bearing 0 and of the category's stopping distance (`configs/slots.yaml`). Otherwise refused, nothing moves. |
| `read_memory()`, `write_memory(key, value)`, `add_note(text)` | memory | JSON values, size caps |

Every robot action is a queued skill (`drive`, `turn`, `arm_pose`, `pick`, `place`, source
`cap_controller`): logged, shown on the dashboard, stopped by Stop, gated by the real backend.

## One turn

1. Messages: system (robot, task, coding rules, API doc, reply format) + the last
   `cap.history_turns` turns (text only) + the new user message (observation; front + wrist images
   when the backend has them and `cap.send_images`).
2. Reply: `CONTINUE` + one ```python block, or `FINISH` (keywords at the start of a line).
   Anything else: the model is told what was wrong; nothing runs.
3. The program runs (at most `cap.turn_timeout_s`, `cap.max_calls_per_turn` tool calls).
4. Next user message: printed output, errors (traceback of the program's own lines), tool-call
   summary, observation (time left, pose, holding, placed per category, detections now, memory).

The run ends when every item is placed (`all_sorted`), at the time limit, at `cap.max_turns`, on
`FINISH` (`model_finish`), on a model/API error (`llm_error`, mission failed), or on Stop.
Each run writes `logs/cap/<run_id>.jsonl` (system prompt, every reply, code, output, tool calls).

## Running

```bash
# offline, scripted replies (free): dummy (2-4 s per mock step) or the paraflex sim
python scripts/run_mission.py --env paraflex --mission cap_sort --llm fake --replies configs/cap/fake_replies_example.yaml
# a real model through OpenRouter (PAID per call): key in the environment, never in a committed file
export OPENROUTER_API_KEY=...            # or cap.llm.api_key_file in configs/local.yaml
python scripts/run_mission.py --env paraflex --mission cap_sort --llm openrouter --model <model-id>
# dashboard: Controller cap -> mission cap_sort -> Start (uses cap.llm from the config)
```

## Open

- **Detector for the real robot** (ours): plan is a cheap OpenRouter vision model returning boxes,
  behind the same `detect_obs` result. Bearing from the box centre needs the front camera's
  horizontal FOV; distance needs the camera's intrinsics, mounting height and tilt (all unmeasured;
  `perception/camera_model.py` holds design values only).
- **Which OpenRouter model** (cost per run vs. code quality); not chosen yet.
- Guard tolerances (`cap.guard`: 6 deg, 0.05 m) are design values; check against the real
  VLA's tolerance to start pose.
- "holding" after a pick = the pick skill's gripper rule (`script.vla.gripper_empty_max`); a
  wrist-image check could be added.
- The sim oracle's object sizes (`cap.oracle`) are stand-ins; they decide from how far a screw is
  "seen" in sim, not on the real robot.
