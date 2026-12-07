"""The tools the code-writing model can call, and their descriptions (the API doc).

As in CaP-X / PhysCaP, the model never sees this code: only each tool's name, signature and
docstring, rendered by `api_doc()`. The bodies forward to a `ToolHost` (the CaP controller), which
runs every robot action through the executor queue (logged, stoppable, gated like any skill).

Placeholders in docstrings (`{vla_sentences}`, `{max_forward_m}` ...) are filled when the doc is
rendered, from configs/categories.yaml and the `cap:` config, so the numbers the model reads are
the numbers the code enforces.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any, Protocol


class ToolError(Exception):
    """A tool could not run (bad argument, no detector ...). The program may catch it."""


class ToolHost(Protocol):
    def call(self, name: str, **kwargs: Any) -> Any: ...


class LekiwiTools:
    """Tools of the LeKiwi sorting task. Units: metres, degrees; + angle = counter-clockwise (left)."""

    NAMES = ("move_forward", "rotate", "detect_obs", "detect_obs_vlm", "ask_vision", "inference_vla", "get_pose",
             "read_memory", "write_memory", "add_note")

    def __init__(self, host: ToolHost) -> None:
        self._host = host

    def functions(self) -> dict[str, Callable[..., Any]]:
        return {n: getattr(self, n) for n in self.NAMES}

    # ------------------------------------------------------------------ motion
    def move_forward(self, distance_m: float) -> dict:
        """Drive straight along the robot's current heading, then stop. Blocks until done.

        Args:
            distance_m: metres. Positive = forward (at most {max_forward_m} m per call).
                Negative = back up (at most {max_backward_m} m per call: the robot cannot see behind it,
                so only back up along the way you came).

        Returns:
            {{"ok": bool, "moved_m": float, "pose": {{"x": m, "y": m, "heading_deg": deg}}, "error": str | None}}
            ok is False when the move was refused or stopped (for example at the keep-in boundary);
            nothing more happens in that case.

        Notes:
            The pose is odometry: it drifts (around 10 % of the distance on the real robot). Re-run
            detect_obs() after every move instead of trusting coordinates computed earlier.
        """
        return self._host.call("move_forward", distance_m=distance_m)

    def rotate(self, angle_deg: float) -> dict:
        """Turn in place. Blocks until done.

        Args:
            angle_deg: degrees, + = counter-clockwise (left), - = clockwise (right);
                at most {max_rotate_deg} degrees either way per call.

        Returns:
            {{"ok": bool, "pose": {{"x", "y", "heading_deg"}}, "error": str | None}}
        """
        return self._host.call("rotate", angle_deg=angle_deg)

    def get_pose(self) -> dict:
        """Current odometry pose: {{"x": m, "y": m, "heading_deg": deg}}. (0, 0, 0) = where the run started,
        x = the direction the robot faced at the start. Drifts; see move_forward()."""
        return self._host.call("get_pose")

    # -------------------------------------------------------------- perception
    def detect_obs(self, camera: str = "front") -> list:
        """Detect the task's objects in the current camera image.

        Args:
            camera: "front" (the only camera with distances for now).

        Returns:
            A list, one dict per object seen:
            {{"label": str,            # e.g. "screw", "blue marker", "green box"
              "category": str,         # "screws" | "markers" | "tools"; for a container: the category it takes
              "kind": str,             # "item" (to pick) | "container" (to place into)
              "bearing_deg": float,    # horizontal angle from the robot's heading, + = left
              "distance_m": float | None,  # robot centre -> object centre; None if it cannot be estimated
              "conf": float,           # 0..1
              "box": [u0, v0, u1, v1]}}   # image box, 0..1 of the image width / height
            Sorted by distance (nearest first).

        Notes:
            The camera sees about {hfov_deg} degrees wide. Small items (screws) are only detected from
            close by, and objects outside the view are not returned: an empty list does NOT mean the
            object is gone. Rotate (e.g. 30-40 degree steps) and detect again to search.
            BLIND ZONE: the camera cannot see the floor closer than about {blind_m} m from the robot
            centre, so at the stopping distance the target is NOT in the image. Approach recipe:
            detect the target from 0.4-0.6 m away, rotate to centre it (bearing near 0), detect
            again, then move_forward(distance_m - stopping distance) blind and call inference_vla
            right away. inference_vla remembers that last sighting and follows it with odometry.
            "warning" (str | None) in a result marks a doubtful distance (box cut off, size disagrees).
            Raises ToolError if no detector is available.
        """
        return self._host.call("detect_obs", camera=camera)

    def detect_obs_vlm(self, camera: str = "front") -> list:
        """Detect the task's objects with a large vision model instead of the fast detector.

        Same result format as detect_obs() (with camera="wrist": no bearing / distance, both None).
        SLOW (several seconds) and limited to {vision_max_calls} calls per run in total with
        ask_vision(): do NOT use it in loops or as the normal detector. Use it when detect_obs() keeps
        missing an object you expect to be in view, labels look wrong, or results disagree.
        Raises ToolError if no vision model is available or the limit is reached.
        """
        return self._host.call("detect_obs_vlm", camera=camera)

    def ask_vision(self, question: str, camera: str = "front") -> str:
        """Ask a large vision model a question about the current image; returns a short text answer.

        Args:
            question: e.g. "Is the screw still on the floor in front?", "Is the gripper holding a marker?",
                "Which object is closest to the green box?".
            camera: "front" or "wrist" (the wrist camera looks at the gripper).

        SLOW (several seconds) and shares the limit of {vision_max_calls} calls per run with
        detect_obs_vlm(). Use it to check situations the other tools cannot tell you about (did a
        grasp really hold the item, is something blocking the way); never for routine positioning.
        The answer is free text: do not parse numbers from it for driving.
        """
        return self._host.call("ask_vision", question=question, camera=camera)

    # ------------------------------------------------------------------- VLA
    def inference_vla(self, instruction: str) -> dict:
        """Run the learned grasping policy (VLA) for ONE pick or ONE place, then fold the arm for driving.

        Args:
            instruction: EXACTLY one of these sentences, copied verbatim (any other text is refused):
                {vla_sentences}

        Before it runs, this call checks, and refuses (nothing moves) if any check fails:
            - pick: the gripper is empty; place: an item is held, and the sentence's container is
              the held item's category.
            - The last detect_obs() sighting of the target (the item of that category for a pick,
              the container for a place), carried to the current pose by odometry, is within
              {bearing_tol_deg} degrees of bearing 0 and within {distance_tol_m} m of the stopping
              distance: {standoffs}. The sighting must be recent: at most {max_track_m} m driven and
              {max_track_deg} degrees turned since (otherwise back up and detect again).
            The arm is moved to its start pose for you before the policy runs, and folded after.

        Returns:
            {{"ok": bool,              # pick: the item is now held; place: the gripper let go
              "refused": str | None,   # why it did not run (nothing moved), else None
              "holding": bool,         # an item is in the gripper after the call
              "error": str | None}}    # the policy ran but failed
            A failed pick can be retried: re-detect, re-centre, call again.
        """
        return self._host.call("inference_vla", instruction=instruction)

    # ----------------------------------------------------------------- memory
    def read_memory(self) -> dict:
        """Everything remembered in this run (a copy):
            {{"progress": {{"placed": {{category: n}}, "total": {{category: n}}}},   # updated by the tools
              "holding": None | {{"category": str}},                               # updated by the tools
              "pose": {{...}}, "last_detections": [...],                           # updated by the tools
              "agent": {{key: value}},                                             # yours: write_memory()
              "notes": [str]}}                                                    # yours: add_note()
        Variables you define in one program are also kept for the next program."""
        return self._host.call("read_memory")

    def write_memory(self, key: str, value: object) -> None:
        """Store a JSON-serialisable value under memory["agent"][key] (overwrites). Use it for what you
        want to see in every later turn, e.g. where you last saw a container."""
        return self._host.call("write_memory", key=key, value=value)

    def add_note(self, text: str) -> None:
        """Append a short free-text note to memory["notes"] (kept for the whole run, shown every turn)."""
        return self._host.call("add_note", text=text)


def api_doc(fill: dict[str, Any]) -> str:
    """The API doc given to the model: `name(signature)` and the docstring of every tool, with the
    placeholders filled from `fill`."""
    lines: list[str] = []
    for name in LekiwiTools.NAMES:
        fn = getattr(LekiwiTools, name)
        sig = inspect.signature(fn, eval_str=True)   # plain `float`, not the string 'float'
        params = [p for p in sig.parameters.values() if p.name != "self"]
        sig = sig.replace(parameters=params)
        doc = (inspect.getdoc(fn) or "").format(**fill)
        lines.append(f"{name}{sig}")
        lines.extend(f"    {ln}" if ln else "" for ln in doc.splitlines())
        lines.append("")
    return "\n".join(lines).strip()
