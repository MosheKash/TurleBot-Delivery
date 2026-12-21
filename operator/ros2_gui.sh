#!/usr/bin/env bash
# Open a shell (or run a command) inside the Pi's ROS 2 Humble container with
# X11 forwarded to this machine, so rviz2 / rqt / rqt_graph windows show up here.
#
#   operator/ros2_gui.sh                       # interactive shell in the container
#   operator/ros2_gui.sh rqt_graph             # run one GUI tool
#   operator/ros2_gui.sh rviz2
#   operator/ros2_gui.sh ros2 run rqt_robot_steering rqt_robot_steering
#
# Needs `xorg-xauth` locally for proper cookies (sudo pacman -S xorg-xauth).
# Without it, this script falls back to `xhost +si:localuser:$USER` so the ssh
# client can connect to the local XWayland display without a cookie.
#
# The container (compose project ~/ros2_docker on the Pi) already sets
# XAUTHORITY, QT_X11_NO_MITSHM=1 and LIBGL_ALWAYS_SOFTWARE=1; we just pass the
# per-session DISPLAY that sshd allocated.
set -euo pipefail
PI="${PI:-ubuntu@172.20.10.13}"
CONTAINER="${CONTAINER:-ros2_humble}"

if ! command -v xauth >/dev/null 2>&1; then
    xhost "+si:localuser:$USER" >/dev/null
fi

if [ $# -eq 0 ]; then
    cmd="bash"
else
    cmd="$(printf '%q ' "$@")"
fi

# -Y: trusted forwarding (rviz2/Qt need extensions blocked under untrusted -X)
# -C: compression helps a lot with software-rendered rviz2 frames over Wi-Fi
exec ssh -Y -C -t "$PI" \
    "docker exec -it -e DISPLAY=\"\$DISPLAY\" $CONTAINER bash -ic $(printf '%q' "$cmd")"
