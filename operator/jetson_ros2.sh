#!/usr/bin/env bash
# Open a shell (or run a command) in the Jetson's ROS 2 Humble container with
# X11 forwarded to this machine, so rviz2 / rqt_graph windows show up here.
#
#   operator/jetson_ros2.sh               # interactive shell in the container
#   operator/jetson_ros2.sh rqt_graph     # run one GUI tool
#   operator/jetson_ros2.sh rviz2
#
# Runs ~/ros2_humble/ros2.sh on the Jetson, which starts the container (or
# docker-execs into it if it's already running). 
# Forwarded windows render with Mesa (CPU) on the Jetson; for GPU rendering run
# ~/ros2_humble/ros2.sh on the Jetson's own desktop instead.
set -euo pipefail
JETSON="${JETSON:-admin@172.20.10.14}"

# No xauth on this machine -> let the ssh client reach XWayland without a cookie.
if ! command -v xauth >/dev/null 2>&1; then
    xhost "+si:localuser:$USER" >/dev/null
fi

cmd=""
[ $# -gt 0 ] && cmd="$(printf '%q ' "$@")"

# -Y: trusted forwarding (Qt needs it), -C: compression over Wi-Fi
exec ssh -Y -C -t "$JETSON" "~/ros2_humble/ros2.sh $cmd"
