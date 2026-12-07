"""VLA execution as a skill: `pick` / `place` with implementation `policy` (scripted controller,
docs/HIGH_LEVEL_CONTROLLER.md).

The skill owns the robot for the whole execution: every control tick it reads the arm state,
asks the policy for `arm_*.pos` targets and sends them with the base forced to zero. It ends the
execution itself (the policy does not say "done"):

- **home**: the arm left the home pose (arming), came back and stayed still at home for
  `still_s` -> finished; then the gripper decides success (pick: closed on something,
  place: open);
- **timeout**: not finished within `timeout_s`;
- **stuck**: still, away from home, for `stuck_s`;
- **idle**: never left home and stayed still for `stuck_s` (policy did nothing).

`place(release=true)` skips the policy and only opens the gripper where the arm is (last resort
after failed places, so the next pick starts with an empty gripper).

The policy comes from `SkillSettings.vla` (a provider with `make(kind, instruction, params)` and
`release(station)`): the paraflex mock VLA (backends/paraflex_tools.py) or SmolVLA
(skills/smolvla.py). Mock results are not evidence.
"""

from __future__ import annotations

import asyncio
from typing import Any

from ..core.registry import SkillSpec
from . import SkillSettings
from .base import SkillContext, SkillError

ARM_JOINT_KEYS = ("arm_shoulder_pan.pos", "arm_shoulder_lift.pos", "arm_elbow_flex.pos",
                  "arm_wrist_flex.pos", "arm_wrist_roll.pos")  # gripper excluded
GRIPPER = "arm_gripper.pos"


class VlaStopRule:
    """Decides when a VLA execution is over from the arm joint stream (degrees)."""

    def __init__(self, cfg: Any, home: dict[str, float]) -> None:
        self.cfg = cfg
        self.home = {k: float(v) for k, v in home.items() if k in ARM_JOINT_KEYS}
        if not self.home:
            raise ValueError("home pose has no arm joints")
        self.t0: float | None = None
        self.prev: tuple[float, dict[str, float]] | None = None
        self.armed = False
        self.home_since: float | None = None
        self.stuck_since: float | None = None
        self.idle_since: float | None = None
        self.max_away = 0.0

    def distance(self, arm: dict[str, float]) -> float:
        return max(abs(float(arm[k]) - v) for k, v in self.home.items() if k in arm)

    def update(self, t: float, arm: dict[str, float]) -> str | None:
        c = self.cfg
        if self.t0 is None:
            self.t0 = t
        elapsed = t - self.t0
        dist = self.distance(arm)
        self.max_away = max(self.max_away, dist)
        speed = 0.0
        if self.prev is not None and t > self.prev[0]:
            pt, pa = self.prev
            speed = max(abs(float(arm[k]) - pa[k]) for k in self.home if k in arm and k in pa) / (t - pt)
        self.prev = (t, {k: float(arm[k]) for k in self.home if k in arm})
        if dist > c.leave_home_deg:
            self.armed = True
        if elapsed >= c.timeout_s:
            return "timeout"
        still = speed <= c.still_deg_s
        at_home = dist <= c.home_tol_deg
        if elapsed < c.min_run_s:
            return None
        self.home_since = (self.home_since if self.home_since is not None else t) if (
            self.armed and at_home and still) else None
        if self.home_since is not None and t - self.home_since >= c.still_s:
            return "home"
        self.stuck_since = (self.stuck_since if self.stuck_since is not None else t) if (
            self.armed and not at_home and still) else None
        if self.stuck_since is not None and t - self.stuck_since >= c.stuck_s:
            return "stuck"
        self.idle_since = (self.idle_since if self.idle_since is not None else t) if (
            not self.armed and still) else None
        if self.idle_since is not None and t - self.idle_since >= c.stuck_s:
            return "idle"
        return None


def _now(port: Any) -> float:
    """Simulator time when the backend reports it (a sim may run slower than real time)."""
    obs = getattr(getattr(port, "state", None), "last_obs", None) or {}
    return float(obs["sim_time_s"]) if "sim_time_s" in obs else float(port.clock())


class VlaSkill:
    operator_driven = False

    def __init__(self, kind: str, settings: SkillSettings) -> None:
        self.kind = kind
        self.s = settings

    def _provider(self) -> Any:
        v = self.s.vla
        return v() if callable(v) and not hasattr(v, "make") else v

    async def run(self, ctx: SkillContext, parameters: dict[str, Any]) -> dict[str, Any]:
        port = ctx.robot
        if port is None or not hasattr(port, "arm_state"):
            raise SkillError("the VLA needs a live robot port with an arm (environment paraflex, or real armed)")
        provider = self._provider()
        script = self.s.script
        if provider is None or script is None:
            raise SkillError("no VLA runner here (script.policy: mock needs environment paraflex; "
                             "smolvla needs lerobot + torch)")
        if ctx.injected == "fail":
            raise SkillError("injected failure")
        await port.act(0.0, 0.0, 0.0)  # fresh observation, base stopped
        if not port.arm_state():
            raise SkillError("backend reports no arm joints")
        if self.kind == "place" and parameters.get("release"):
            return await self._release(ctx, port, provider, script, parameters)
        cats = self.s.categories
        category = parameters.get("category") if self.kind == "pick" else parameters.get("station")
        instruction = cats.instruction(self.kind, category) if cats is not None and category else None
        if not instruction:
            raise SkillError(f"no instruction for {self.kind} {category!r} (configs/categories.yaml)")
        if hasattr(provider, "ensure_loaded"):  # SmolVLA: load the model off the event loop
            ctx.report_progress(0.02, "loading the VLA model")
            await asyncio.to_thread(provider.ensure_loaded)
            await port.act(0.0, 0.0, 0.0)  # fresh observation after the wait
        policy = provider.make(self.kind, instruction, parameters)
        rule = VlaStopRule(script.vla, script.poses["home"])
        ctx.report_progress(0.05, f"VLA: {instruction}")
        t0 = _now(port)
        end = None
        arm = port.arm_state()
        max_grip = float(arm.get(GRIPPER, 0.0))
        while end is None:
            t = _now(port) - t0
            end = rule.update(t, arm)
            if end is not None:
                break
            targets = policy.step(t, arm) or {}
            await port.act(0.0, 0.0, 0.0, arm=targets)  # base forced to zero during the VLA
            arm = port.arm_state()
            max_grip = max(max_grip, float(arm.get(GRIPPER, 0.0)))
            ctx.report_progress(min(0.95, 0.05 + t / script.vla.timeout_s), f"VLA: {instruction} ({t:.0f} s)")
        gripper = float(arm.get(GRIPPER, 0.0))
        out: dict[str, Any] = {"instruction": instruction, "ended": end, "duration_s": round(_now(port) - t0, 2),
                               "gripper": round(gripper, 1), "max_gripper": round(max_grip, 1),
                               "end_from_home_deg": round(rule.distance(arm), 1),
                               "max_away_deg": round(rule.max_away, 1),
                               "policy": getattr(policy, "name", "?"), "mock": bool(getattr(policy, "mock", False)),
                               "physical_evidence": not getattr(policy, "mock", False)}
        if end != "home":
            raise SkillError(f"VLA did not finish ({end} after {out['duration_s']} s, {out['end_from_home_deg']} deg "
                             f"from home at the end, gripper {gripper:.0f}): {instruction}")
        if self.kind == "pick":
            out["holding"] = gripper > script.vla.gripper_empty_max
            if not out["holding"]:
                raise SkillError(f"gripper closed on nothing ({gripper:.0f} <= {script.vla.gripper_empty_max:.0f}): "
                                 f"{instruction} missed")
        else:
            # Released = the gripper OPENED during the run: the demos (real robot 2026-12-07) open over the
            # container, then close the gripper again on the way back to home, so the final value is ~2.
            out["released"] = max_grip >= script.vla.gripper_open_min
            if not out["released"]:
                raise SkillError(f"gripper never opened (max {max_grip:.0f} < {script.vla.gripper_open_min:.0f}) "
                                 f"during: {instruction}")
        ctx.report_progress(1.0, f"VLA done: {instruction}")
        return out

    async def _release(self, ctx: SkillContext, port: Any, provider: Any, script: Any,
                       parameters: dict[str, Any]) -> dict[str, Any]:
        arm = port.arm_state()
        targets = {**{k: v for k, v in arm.items() if k in ARM_JOINT_KEYS}, GRIPPER: script.mock_vla.open_gripper}
        t0 = _now(port)
        while _now(port) - t0 < 3.0 and port.arm_state().get(GRIPPER, 0.0) < script.vla.gripper_open_min:
            await port.act(0.0, 0.0, 0.0, arm=targets)
        drop = provider.release(str(parameters.get("station") or "table"))
        ctx.report_progress(1.0, "gripper opened (release without the VLA)")
        return {"released": True, "release_only": True, "gripper": round(port.arm_state().get(GRIPPER, 0.0), 1),
                **(drop or {})}


def pick_vla(settings: SkillSettings, spec: SkillSpec) -> VlaSkill:
    return VlaSkill("pick", settings)


def place_vla(settings: SkillSettings, spec: SkillSpec) -> VlaSkill:
    return VlaSkill("place", settings)
