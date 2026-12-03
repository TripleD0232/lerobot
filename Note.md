RPi:
<!-- python -m lerobot.robots.lekiwi.lekiwi_host --robot.id=rll_lekiwi --host.connection_time_s=3600   --robot.cameras='{"front": {"type": "opencv", "index_or_path": "/dev/video0", "width": 640, "height": 480, "fps": 30, "fourcc": "MJPG", "rotation": 0}, "wrist": {"type": "opencv", "index_or_path": "/dev/video2", "width": 480, "height": 640, "fps": 30, "fourcc": "MJPG", "rotation": 90}}' -->
python -m lerobot.robots.lekiwi.lekiwi_host --robot.id=rll_lekiwi --host.connection_time_s=3600   --robot.cameras='{"front": {"type": "opencv", "index_or_path": "/dev/video0", "width": 640, "height": 480, "fps": 30, "fourcc": "MJPG", "rotation": 0}, "wrist": {"type": "opencv", "index_or_path": "/dev/video2", "width": 640, "height": 480, "fps": 30, "fourcc": "MJPG", "rotation": 0}}'

PC:
python examples/lekiwi/record_real.py --ip 192.168.0.17 --repo-id jjjff/lekiwi_grab_cube_real_test0
# own menu: --tasks "Grab the red cube" "Grab the blue cube" "Put the cube in the basket"

