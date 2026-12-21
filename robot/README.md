# Robot (Raspberry Pi 4 on the TurtleBot3)

| Path | Goes to (on the Pi) | What |
|---|---|---|
| `docker/Dockerfile`, `docker/compose.yaml` | `~/ros2_docker/` | ROS 2 Humble image `ros2-humble-tb3` and the always-on container `ros2_humble` (host network/PID/IPC, `/dev`, `~/ros2_ws` → `/root/ros2_ws`) |
| `scripts/auto_start.sh` | `~/auto_start.sh` | Starts the whole robot stack in the container (`true` = self-driving allowed; nothing moves until Start) |
| `scripts/check_devices.sh` | `~/check_devices.sh` | Checks OpenCR, lidar, camera, mic receiver and speaker; exit code = number missing |
| `netplan/*.example` | `/etc/netplan/` | Wi-Fi + fixed address example |

The ROS packages themselves live in [`../ros2_ws/src`](../ros2_ws/src). `scripts/deploy_pi.sh` copies all
of this and builds. Setup: [docs/setup.md](../docs/setup.md). Running: [docs/running.md](../docs/running.md).
