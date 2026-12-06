#!/usr/bin/env python3
"""SUPERVISED base creep test on the real LeKiwi (docs/PLAN.md to-do 12). MOVES THE ROBOT.

Run only with a person at the robot, hand on the power switch, robot on the FLOOR (not the
table) with free space around it, arm in a safe tucked pose, and the dashboard / teleop /
lerobot-record NOT connected (they share the host's sockets).

    python scripts/real_base_creep_test.py --ip <pi ip> --i-am-supervising
    python scripts/real_base_creep_test.py --dry-run          # fake client, no network, no motion

Steps (each waits for Enter; Ctrl-C at any time sends a zero command and exits):
  0. observe 2 s: observation rate, base velocities ~0, arm positions present
  1. forward  +x 0.03 m/s for 2 s  (expect ~6 cm; measure with a tape)
  2. backward -x 0.03 m/s for 2 s
  3. left     +y 0.03 m/s for 2 s  (LeRobot convention: +y = left; verify)
  4. rotate   +15 deg/s for 2 s     (expect ~30 deg counter-clockwise seen from above; verify sign)
  5. watchdog: send one 0.03 m/s command, then nothing: the host must stop the base within ~0.5 s
For each step it prints the odometry integrated from the reported x.vel / y.vel / theta.vel,
so you can compare it with the tape measurement. Write the results into docs (to-do 12).

Commands go through RealLeKiwiBackend's gated path (arm held at its observed pose, limits from
real.motion, refused on stale observations).
"""

from __future__ import annotations

import argparse
import asyncio
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lekiwi_control.backends.real import RealLeKiwiBackend  # noqa: E402
from lekiwi_control.core.config import RealConfig, RealMotionConfig  # noqa: E402
from lekiwi_control.geometry2d import Pose2  # noqa: E402
from lekiwi_control.geometry2d import integrate  # noqa: E402

STEPS = [
    ("forward +x", (0.03, 0.0, 0.0), 2.0),
    ("backward -x", (-0.03, 0.0, 0.0), 2.0),
    ("left +y", (0.0, 0.03, 0.0), 2.0),
    ("rotate +15 deg/s", (0.0, 0.0, 15.0), 2.0),
]


async def drive(b: RealLeKiwiBackend, cmd: tuple[float, float, float], seconds: float, hz: float) -> Pose2:
    odom = Pose2(0.0, 0.0, 0.0)
    t_end = time.monotonic() + seconds
    last = time.monotonic()
    while True:
        now = time.monotonic()
        live = now < t_end
        c = cmd if live else (0.0, 0.0, 0.0)
        await b.send_action({"x.vel": c[0], "y.vel": c[1], "theta.vel": c[2]}, owner="creep-test")
        await asyncio.sleep(1.0 / hz)
        obs = await b.get_observation()
        now2 = time.monotonic()
        odom = integrate(odom, float(obs.get("x.vel", 0.0)), float(obs.get("y.vel", 0.0)),
                         math.radians(float(obs.get("theta.vel", 0.0))), now2 - last)
        last = now2
        if not live and now2 > t_end + 0.6:  # keep sending zeros briefly, then stop
            return odom


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ip", default=None)
    ap.add_argument("--i-am-supervising", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="fake client from tests/ (no network, no motion)")
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--yes", action="store_true", help="dry-run only: do not wait for Enter")
    args = ap.parse_args()
    factory = None
    if args.dry_run:
        sys.path.insert(0, str(ROOT / "tests"))
        from fake_lekiwi import FakeFactory  # noqa: PLC0415

        factory = FakeFactory()
        args.ip = args.ip or "192.0.2.10"
    elif not (args.ip and args.i_am_supervising):
        sys.exit("needs --ip and --i-am-supervising (or --dry-run). This script MOVES the robot.")
    cfg = RealConfig(remote_ip=args.ip, motion=RealMotionConfig(enabled=True), stale_after_s=0.5)
    b = RealLeKiwiBackend(cfg, factory)

    def wait(msg: str) -> None:
        if args.dry_run and args.yes:
            print(f"[dry-run] {msg}")
            return
        input(f"{msg}  [Enter to run, Ctrl-C to abort] ")

    await b.connect()
    try:
        await asyncio.sleep(2.0)
        st = b.robot_state()
        print(f"observations: fps={st['fps']} age={st['age_s']} base_vel={st['base_vel']}")
        print(f"arm joints: {st['joints']}")
        if not args.dry_run:
            if input("Type MOVE to arm the base (robot on the floor, person at the switch): ").strip() != "MOVE":
                sys.exit("not armed")
        b.arm()
        print("ARMED")
        for name, cmd, secs in STEPS:
            wait(f"step: {name} {cmd} for {secs} s")
            o = await drive(b, cmd, secs, args.hz)
            print(f"  odometry from reported velocities: x={o.x:+.3f} m y={o.y:+.3f} m yaw={math.degrees(o.yaw):+.1f} deg"
                  f"  (commanded: {cmd[0] * secs:+.3f} m, {cmd[1] * secs:+.3f} m, {cmd[2] * secs:+.1f} deg)")
        wait("step: watchdog (one 0.03 m/s command, then silence)")
        await b.send_action({"x.vel": 0.03, "y.vel": 0.0, "theta.vel": 0.0}, owner="creep-test")
        t0 = time.monotonic()
        while time.monotonic() - t0 < 2.0:
            await asyncio.sleep(0.1)
            st = b.robot_state()
            print(f"  t={time.monotonic() - t0:4.1f}s x.vel={st['base_vel']['x.vel']}")
        print("expect x.vel back to ~0 within ~0.5 s (host watchdog). Record what you saw.")
    except KeyboardInterrupt:
        print("aborted")
    finally:
        await b.disarm("creep test end")
        await b.disconnect()
        print(f"disarmed; commands sent: {b.sent_commands}")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
