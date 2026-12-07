#!/usr/bin/env python
"""Run one mission from the command line (no dashboard), printing every step.

    # simulation (the teammate's MuJoCo scene), mock VLA, video of the overview camera
    python scripts/run_mission.py --env paraflex --mission scripted_centre --video outputs/run.mp4

    # real robot: dry run (gripper open/close instead of the VLA), seats of configs/slots_test.yaml
    python scripts/run_mission.py --env real --mission dry_centre --slots configs/slots_test.yaml --arm

    # code-as-policy: scripted replies (offline, free) or an OpenRouter model (paid; key in $OPENROUTER_API_KEY)
    python scripts/run_mission.py --env paraflex --mission cap_sort --llm fake --replies configs/cap/fake_replies_example.yaml
    python scripts/run_mission.py --env paraflex --mission cap_sort --llm openrouter --model <openrouter-model-id>

Real robot: needs configs/local.yaml (real.remote_ip, real.motion.enabled: true, and for the dry run
real.motion.gripper_enabled + gripper_range; for VLA runs real.motion.arm_enabled), lekiwi_host running
on the Pi, and `--arm` (asks you to type ARM). Ctrl+C stops the base and disarms.
--step: step-by-step mode, you answer Pass/Fail after every step (competition mode off).
Simulation results are not evidence of physical success.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lekiwi_control.core.config import load_config  # noqa: E402
from lekiwi_control.core.runtime import Runtime  # noqa: E402


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", choices=["paraflex", "real", "dummy"], default="paraflex")
    ap.add_argument("--mission", required=True, choices=["dry_centre", "dry_direct", "scripted_centre", "scripted_direct",
                                                            "cap_sort"])
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--slots", help="seat table (default paths.slots, configs/slots.yaml)")
    ap.add_argument("--items", help="comma-separated item seats in order (default script.order / the seat table)")
    ap.add_argument("--policy", choices=["mock", "smolvla"], help="override script.policy")
    ap.add_argument("--llm", choices=["fake", "openrouter"], help="cap_sort: override cap.llm.provider")
    ap.add_argument("--model", help="cap_sort: OpenRouter model id (cap.llm.model)")
    ap.add_argument("--replies", help="cap_sort with --llm fake: YAML list of scripted replies")
    ap.add_argument("--detector", choices=["oracle", "service"], help="cap_sort: detect_obs source (cap.detector.source)")
    ap.add_argument("--detector-url", help="cap_sort: detector service URL (cap.detector.url)")
    ap.add_argument("--step", action="store_true", help="step-by-step: answer Pass/Fail after every step")
    ap.add_argument("--video", help="write an mp4 (paraflex: overview camera, real: front camera)")
    ap.add_argument("--camera", help="camera for --video (default overview in paraflex, front on the real robot)")
    ap.add_argument("--arm", action="store_true", help="real robot: arm motion (asks for confirmation)")
    ap.add_argument("--yes", action="store_true", help="real robot: skip the typed confirmation (you are at the robot)")
    return ap.parse_args()


class Video:
    def __init__(self, path: str, backend, camera: str, fps: float = 10.0) -> None:
        import cv2  # noqa: PLC0415

        self.cv2, self.path, self.b, self.cam, self.period = cv2, path, backend, camera, 1.0 / fps
        self.w = None
        self.n = 0
        self.task: asyncio.Task | None = None

    async def run(self) -> None:
        cv2 = self.cv2
        while True:
            fr = self.b.latest_frame(self.cam)
            if fr is not None:
                img = cv2.cvtColor(fr[0], cv2.COLOR_RGB2BGR)
                if self.w is None:
                    Path(self.path).parent.mkdir(parents=True, exist_ok=True)
                    h, w = img.shape[:2]
                    self.w = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), 1.0 / self.period, (w, h))
                self.w.write(img)
                self.n += 1
            await asyncio.sleep(self.period)

    def start(self) -> None:
        self.task = asyncio.get_running_loop().create_task(self.run())

    def close(self) -> None:
        if self.task is not None:
            self.task.cancel()
        if self.w is not None:
            self.w.release()
            print(f"video: {self.path} ({self.n} frames)")


async def main(a: argparse.Namespace) -> int:
    cap = a.mission == "cap_sort"
    over: dict = {"environment": "dummy", "controller": "cap" if cap else "script"}
    llm = {k: v for k, v in (("provider", a.llm), ("model", a.model),
                             ("fake_replies", str(Path(a.replies).resolve()) if a.replies else None)) if v}
    if llm:
        over["cap"] = {"llm": llm}
    det = {k: v for k, v in (("source", a.detector), ("url", a.detector_url)) if v}
    if det:
        over.setdefault("cap", {})["detector"] = det
    if a.slots:
        over.setdefault("paths", {})["slots"] = a.slots
    if a.items:
        over.setdefault("script", {})["order"] = [s.strip() for s in a.items.split(",") if s.strip()]
    if a.policy:
        over.setdefault("script", {})["policy"] = a.policy
    rt = Runtime(load_config(a.config, overrides=over))
    video = None
    try:
        if a.env != "dummy":
            reason = rt.environment_reason(a.env)
            if reason:
                print(f"environment {a.env} unavailable: {reason}")
                return 2
            t = time.time()
            await rt.select_environment(a.env)
            if a.env == "real":
                await rt.robot_connect()
                for _ in range(50):
                    if rt.robot_state()["connected"]:
                        break
                    await asyncio.sleep(0.1)
                if not a.arm:
                    print("real robot connected READ-ONLY; add --arm to run a mission (it moves the robot)")
                    return 2
                if not a.yes:
                    ans = await asyncio.to_thread(input, "The robot will MOVE. Clear the area, hand on the stop. Type ARM: ")
                    if ans.strip() != "ARM":
                        print("not armed")
                        return 2
                rt.robot_arm()
            print(f"{a.env} ready in {time.time() - t:.1f} s")
        if a.video and a.env != "dummy":
            cam = a.camera or ("overview" if a.env == "paraflex" else "front")
            video = Video(a.video, rt.observed_backend(a.env), cam)
            video.start()
        rt.start_mission(a.mission, competition=not a.step)
        print(f"mission {a.mission} started ({'step-by-step' if a.step else 'competition mode'}); Ctrl+C stops")
        seen: dict[str, str] = {}
        owner = rt.cap_controller if cap else rt.script_controller
        shown = 0
        while owner.active:
            if cap:
                for t in rt.cap_controller.transcript[shown:]:
                    if "stdout" not in t and t["decision"] == "continue":
                        break  # program still running
                    shown += 1
                    print(f"--- turn {t['turn']}: {t['decision']}")
                    if t.get("code"):
                        print("\n".join("    | " + ln for ln in t["code"].splitlines()))
                    for key in ("stdout", "stderr"):
                        if t.get(key):
                            print(f"    {key}: " + t[key].rstrip().replace("\n", "\n            "))
            for it in rt.executor.queue_view()["items"]:
                st = it["status"]
                if seen.get(it["item_id"]) == st:
                    continue
                seen[it["item_id"]] = st
                if st == "RUNNING":
                    print(f"  > {it['action_id']} {json.dumps(it['parameters'])}  ({it.get('rationale') or ''})")
                elif st in ("SUCCEEDED", "FAILED", "TIMED_OUT", "CANCELLED"):
                    r = it.get("result") or {}
                    v = r.get("verification") or {}
                    note = v.get("notes") or r.get("error") or ""
                    print(f"    {st} [{v.get('status') or '-'}] {note}")
                elif st == "AWAITING_VERIFICATION" and a.step:
                    ans = await asyncio.to_thread(input, f"    {it['action_id']} done - pass? [Y/n] ")
                    rt.executor.verify(it["execution_id"], not ans.strip().lower().startswith("n"), "CLI operator")
            await asyncio.sleep(0.1)
        m = owner.mission
        d = m.details or {}
        keys = (("sorted", "turn", "picks", "places", "refusals", "tool_calls", "program_errors", "llm")
                if cap else ("sorted", "skips", "given_up", "retries", "pick_attempts", "place_attempts"))
        print(f"mission {m.state}: " + json.dumps({k: d.get(k) for k in (*keys, "elapsed_s", "end_reason")}))
        if d.get("error"):
            print(f"error: {d['error']}")
        return 0 if m.state == "completed" else 1
    except (KeyboardInterrupt, asyncio.CancelledError):
        print("\nstopping")
        return 130
    finally:
        if video is not None:
            video.close()
        await rt.shutdown()  # stops the base, disarms, disconnects


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main(parse())))
    except KeyboardInterrupt:
        sys.exit(130)
