"""LeKiwi host backed by the Ekumen-OS MuJoCo simulation, speaking the *current* lerobot wire format.

Ekumen's own `lekiwi_sim_host` targets lerobot 0.4 (one JSON message with base64 images); the current
`LeKiwiClient` expects a multipart message: a JSON header (state + "_cams") followed by one raw JPEG
per camera. This script runs Ekumen's model through `sim_robot.RealtimeLeKiwiMujoco` (real time) and swaps the transport,
so every LeKiwiClient-based script (teleop, record, cube grasp) can point at 127.0.0.1.

Setup (once):
    git clone https://github.com/Ekumen-OS/lekiwi.git E:/ekumen-lekiwi
    pip install --no-deps -e E:/ekumen-lekiwi/packages/lekiwi_sim   # --no-deps: it pins lerobot==0.4.0

Run (opens the MuJoCo viewer; add --headless for no window):
    python examples/lekiwi/cube_grasp/sim_host.py
Then, in another terminal, any LeKiwiClient script with remote_ip="127.0.0.1".
"""

import argparse
import json
import logging
import time

import cv2
import numpy as np
import zmq
from sim_robot import RealtimeLeKiwiMujoco

from lerobot.robots.lekiwi.config_lekiwi import LeKiwiHostConfig

CAMERAS = ("front", "wrist")
JPEG_QUALITY = 90


def encode_observation(observation: dict) -> list[bytes] | None:
    """JSON header + one raw JPEG per camera, as `lekiwi_host` sends. None until the sim has rendered."""
    if any(observation.get(cam) is None for cam in CAMERAS):
        return None
    state = {k: float(v) for k, v in observation.items() if k not in CAMERAS}
    frames = []
    for cam in CAMERAS:
        ok, jpeg = cv2.imencode(".jpg", observation[cam], [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        frames.append(jpeg.tobytes() if ok else b"")
    header = {"_cams": list(CAMERAS), **state}
    return [json.dumps(header).encode()] + frames


def receive_latest_command(socket: zmq.Socket) -> dict | None:
    try:
        return dict(json.loads(socket.recv_string(zmq.NOBLOCK)))
    except zmq.Again:
        return None


def bind_or_exit(socket: zmq.Socket, port: int) -> None:
    """Binds the socket, or exits with a clear message if another host already owns the port."""
    try:
        socket.bind(f"tcp://*:{port}")
    except zmq.error.ZMQError as e:
        raise SystemExit(
            f"Port {port} is already in use ({e}). Another sim_host.py (or lekiwi_host) is probably running: "
            "use that one, or stop it first."
        ) from e


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--frequency", type=float, default=30.0, help="Host loop frequency (Hz).")
    parser.add_argument(
        "--headless", action="store_true", help="No viewer window (watch the cameras in Rerun)."
    )
    parser.add_argument(
        "--raw-gripper",
        action="store_true",
        help="Gripper in sim degrees (0..100) instead of lerobot's 0..100 %%.",
    )
    parser.add_argument(
        "--jaw-open-deg", type=float, default=100.0, help="Sim gripper fully-open angle (Ekumen's model: 34)."
    )
    parser.add_argument(
        "--wrist-camera-side",
        choices=["left", "right"],
        default="left",
        help="Side of the gripper the wrist camera is mounted on (Ekumen's model: right).",
    )
    parser.add_argument("--level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args()
    logging.basicConfig(level=args.level, format="%(asctime)s | %(levelname)-7s | %(message)s")

    host_cfg = LeKiwiHostConfig()
    context = zmq.Context()
    cmd_socket = context.socket(zmq.PULL)
    cmd_socket.setsockopt(zmq.CONFLATE, 1)
    bind_or_exit(cmd_socket, host_cfg.port_zmq_cmd)
    obs_socket = context.socket(zmq.PUSH)
    # CONFLATE does not support multipart messages: keep a 2-deep send queue, as lekiwi_host does.
    obs_socket.setsockopt(zmq.SNDHWM, 2)
    bind_or_exit(obs_socket, host_cfg.port_zmq_observations)

    robot = RealtimeLeKiwiMujoco(
        headless=args.headless,
        gripper_percent=not args.raw_gripper,
        jaw_open_rad=float(np.deg2rad(args.jaw_open_deg)),
        wrist_camera_side=args.wrist_camera_side,
    )
    robot.connect()
    logging.info(
        "Sim LeKiwi host ready on ports %d/%d", host_cfg.port_zmq_cmd, host_cfg.port_zmq_observations
    )

    last_cmd_time = time.time()
    last_action: dict = {}
    try:
        while robot.is_connected:
            loop_start = time.perf_counter()
            command = receive_latest_command(cmd_socket)
            if command is not None:
                last_action = command
                robot.send_action(command)
                last_cmd_time = time.time()
            elif last_action and time.time() - last_cmd_time > host_cfg.watchdog_timeout_ms / 1000:
                # Watchdog, like the real host: stop the base but keep holding the arm where it was commanded.
                robot.send_action({**last_action, "x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0})

            message = encode_observation(robot.get_observation())
            if message is not None:
                try:
                    obs_socket.send_multipart(message, flags=zmq.NOBLOCK)
                except zmq.Again:
                    logging.debug("Dropping observation, no client connected")

            time.sleep(max(1.0 / args.frequency - (time.perf_counter() - loop_start), 0.0))
    except KeyboardInterrupt:
        pass
    finally:
        robot.disconnect()
        obs_socket.close()
        cmd_socket.close()
        context.term()
        logging.info("Sim host stopped")


if __name__ == "__main__":
    main()
