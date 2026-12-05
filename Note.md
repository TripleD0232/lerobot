RPi:
<!-- python -m lerobot.robots.lekiwi.lekiwi_host --robot.id=rll_lekiwi --host.connection_time_s=3600   --robot.cameras='{"front": {"type": "opencv", "index_or_path": "/dev/video0", "width": 640, "height": 480, "fps": 30, "fourcc": "MJPG", "rotation": 0}, "wrist": {"type": "opencv", "index_or_path": "/dev/video2", "width": 480, "height": 640, "fps": 30, "fourcc": "MJPG", "rotation": 90}}' -->
python -m lerobot.robots.lekiwi.lekiwi_host --robot.id=rll_lekiwi --host.connection_time_s=3600   --robot.cameras='{"front": {"type": "opencv", "index_or_path": "/dev/video0", "width": 640, "height": 480, "fps": 30, "fourcc": "MJPG", "rotation": 0}, "wrist": {"type": "opencv", "index_or_path": "/dev/video2", "width": 640, "height": 480, "fps": 30, "fourcc": "MJPG", "rotation": 0}}'

PC:
python examples/lekiwi/record_real.py --tasks "Pick up the tool" "Grab the cube" "Put the tool in the basket" "Grab the screw" --ip 192.168.0.17 --repo-id jjjff/test-paralflex0 --leader-port=/dev/ttyACM0 --num-episodes 50

resume:
python examples/lekiwi/record_real.py   --tasks "Pick up the tool" "Grab the cube" "Grab the screw"   --ip 192.168.0.17 --repo-id jjjff/paraflex-seperate --leader-port=/dev/ttyACM0   --num-episodes 20 --resume   --root ~/.cache/huggingface/lerobot/jjjff/paraflex-seperate
# own menu: --tasks "Grab the red cube" "Grab the blue cube" "Put the cube in the basket"

Rollout (PC, start the RPi host first; arm moves as soon as the model loads, Ctrl+C to stop):
# ACT
lerobot-rollout --strategy.type=base --policy.path=jjjff/act_lekiwi_grab_cube --robot.type=lekiwi_client --robot.remote_ip=192.168.0.17 --robot.id=rll_lekiwi --robot.cameras='{"front": {"type": "opencv", "index_or_path": "/dev/video0", "width": 640, "height": 480, "fps": 30, "fourcc": "MJPG", "rotation": 0}, "wrist": {"type": "opencv", "index_or_path": "/dev/video2", "width": 640, "height": 480, "fps": 30, "fourcc": "MJPG", "rotation": 0}}' --task="Grab the cube" --duration=30 --display_data=true
# SmolVLA (--rename_map required; add --inference.type=rtc if motion is choppy)
lerobot-rollout --strategy.type=base --policy.path=jjjff/smolvla_lekiwi_grab_cube --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' --robot.type=lekiwi_client --robot.remote_ip=192.168.0.17 --robot.id=rll_lekiwi --robot.cameras='{"front": {"type": "opencv", "index_or_path": "/dev/video0", "width": 640, "height": 480, "fps": 30, "fourcc": "MJPG", "rotation": 0}, "wrist": {"type": "opencv", "index_or_path": "/dev/video2", "width": 640, "height": 480, "fps": 30, "fourcc": "MJPG", "rotation": 0}}' --task="Grab the cube" --duration=30 --display_data=true
# local checkpoint instead of the Hub: --policy.path=outputs/train/<act|smolvla>_lekiwi_grab_cube/checkpoints/<005000|010000|015000|last>/pretrained_model
# GR00T N1.7 (raw Isaac-GR00T checkpoint, so its own script; waits for Enter before moving; base held still; ~10.3 GB GPU)
python examples/lekiwi/run_groot.py --ckpt ~/Downloads/checkpoint-25000 --ip 192.168.0.17 --task "Grab the cube" --duration 30 --display
# checkpoint-30000 (Hub: Maxwell-HSU/lekiwi-grab-cube-n17-cotrain): --ckpt ~/.cache/huggingface/hub/models--Maxwell-HSU--lekiwi-grab-cube-n17-cotrain/snapshots/*/checkpoint-30000

# Data-viz
To use it:
~/lerobot-viz-local/start.sh
Then open http://localhost:3000/<org>/<dataset>/episode_0, for example http://localhost:3000/jjjff/paraflex-seperate/episode_0. Press Ctrl+C to stop it.