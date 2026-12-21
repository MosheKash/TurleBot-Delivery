# Operator laptop tools

No ROS needed; plain Python 3 (Tk) and SSH.

| Tool | What |
|---|---|
| `wasd_client.py [pi-ip]` | The main window: live 1 cm map with robot pose and trail, camera with detections, mission status, Start auto-mapping, WASD driving, save (M) / clear (N) map, record. Talks to `wasd_bridge` on TCP 8765. Run with `/usr/bin/python3` |
| `semantic_viewer.py` | Read-only view of the semantic (colored) map from `semantic_mapper` |
| `jetson_start.sh [start\|stop\|status] [jetson-ip]` | Starts/stops the Jetson's voice side (whisper.cpp + `voice_command_node`) over SSH |
| `battery_ticker.py` | Live battery voltage graph and log (SSH to the Pi) |
| `ros2_gui.sh [cmd]`, `jetson_ros2.sh [cmd]` | rviz2 / rqt / a shell in the Pi's or Jetson's ROS container, X-forwarded |
| `mic_test.py` | Terminal mic level meter and record/playback test (run on the robot) |

SSH: keys are easiest. Otherwise set `JETSON_PASSWORD` for `jetson_start.sh` and `TB_PW` for `battery_ticker.py`.
