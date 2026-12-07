#!/usr/bin/env python3
"""SUPERVISED arm-pose test on the real LeKiwi (before the first contest run). MOVES THE ARM.

Runs the contest's own `arm_pose` skill, one pose at a time: carry -> home -> carry (the poses the
contest mission uses around every VLA call; core.config.ARM_POSES / script.poses). The gripper is
kept as it is (`gripper: hold`). The base is held at zero. No VLA, no driving.

Run only with a person at the robot, hand on the power switch, free space around the arm, and the
dashboard / teleop / lerobot-rollout NOT connected (they share the host's sockets).

    python scripts/real_arm_pose_test.py --ip <pi ip> --i-am-supervising
    python scripts/real_arm_pose_test.py --dry-run --yes      # fake robot (arm follows commands), no network

The gates real.motion.enabled + arm_enabled are switched on for THIS process only (configs/local.yaml
is not changed). Every joint target stays within real.motion.arm_max_step_deg (15) of the observed
position; arm_pose ramps over script.pose_ramp_s. Ctrl-C stops and disarms.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lekiwi_control.core.config import load_config  # noqa: E402
from lekiwi_control.core.runtime import Runtime  # noqa: E402

DONE = ("SUCCEEDED", "FAILED", "TIMED_OUT", "CANCELLED")
STEPS = (("carry", "contest start pose: wrist up, front camera clear"),
         ("home", "where every pick / place demo starts"),
         ("carry", "back to the travel pose"))


def joints(rt: Runtime) -> str:
    j = rt.robot_state().get("joints") or {}
    return "  ".join(f"{k.removeprefix('arm_').removesuffix('.pos')} {v:+.1f}" for k, v in j.items()
                     if isinstance(v, (int, float)))


async def run_pose(rt: Runtime, pose: str, interactive: bool) -> str:
    item = rt.enqueue_human("arm_pose", {"pose": pose, "gripper": "hold"}, None)
    rt.executor.run()  # human-mode items wait for an explicit run (dashboard: Run)
    iid = getattr(item, "item_id", None) or item["item_id"]
    while True:
        it = next((i for i in rt.executor.queue_view()["items"] if i["item_id"] == iid), None)
        st = it["status"] if it else "?"
        if st == "AWAITING_VERIFICATION":
            ok = True
            if interactive:
                ok = not (await asyncio.to_thread(input, "    pose reached and safe? [Y/n] ")).strip().lower().startswith("n")
            rt.executor.verify(it["execution_id"], ok, "arm pose test operator")
        elif st in DONE:
            r = it.get("result") or {}
            if st != "SUCCEEDED":
                print(f"    {st}: {r.get('error') or it.get('message') or ''}")
            return st
        await asyncio.sleep(0.1)


async def main(a: argparse.Namespace) -> int:
    factory = None
    if a.dry_run:
        sys.path.insert(0, str(ROOT / "tests"))
        from fake_lekiwi import FakeFactory  # noqa: PLC0415

        factory = FakeFactory(follow_arm=True)
    elif not (a.ip and a.i_am_supervising):
        print("needs --ip and --i-am-supervising (or --dry-run). This script MOVES the arm.")
        return 2
    real = {"motion": {"enabled": True, "arm_enabled": True}}
    if a.ip or a.dry_run:
        real["remote_ip"] = a.ip or "192.0.2.10"
    rt = Runtime(load_config(a.config, overrides={"environment": "dummy", "controller": "human", "real": real},
                             use_local=not a.dry_run), real_client_factory=factory)
    interactive = not (a.dry_run and a.yes)
    try:
        await rt.select_environment("real")
        await rt.robot_connect()
        await asyncio.sleep(2.2)
        st = rt.robot_state()
        print(f"link: {st.get('fps')} Hz, newest {st.get('age_s')} s old")
        print(f"arm now: {joints(rt)}")
        reason = rt.observed_backend("real").arm_reason()
        if reason:
            print(f"cannot arm: {reason}")
            return 2
        if interactive and (await asyncio.to_thread(
                input, "The ARM will MOVE. Clear the space around it, hand on the switch. Type ARM: ")).strip() != "ARM":
            print("not armed")
            return 2
        rt.robot_arm()
        for pose, why in STEPS:
            if interactive:
                await asyncio.to_thread(input, f"next: arm_pose {pose} ({why})  [Enter to run, Ctrl-C to abort] ")
            st = await run_pose(rt, pose, interactive)
            print(f"  {pose}: {st}   arm: {joints(rt)}")
            if st != "SUCCEEDED":
                return 1
        return 0
    except (KeyboardInterrupt, asyncio.CancelledError):
        print("\nstopping")
        return 130
    finally:
        await rt.shutdown()  # stops, disarms, disconnects
        print("disarmed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ip")
    ap.add_argument("--i-am-supervising", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="fake robot from tests/ (no network, no motion)")
    ap.add_argument("--yes", action="store_true", help="dry-run only: no prompts")
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    try:
        sys.exit(asyncio.run(main(ap.parse_args())))
    except KeyboardInterrupt:
        sys.exit(130)
