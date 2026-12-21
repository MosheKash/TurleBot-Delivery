#!/usr/bin/env bash
# Copy the robot code from this repo to the TurtleBot's Pi and build it in the ros2_humble container.
#
#   scripts/deploy_pi.sh [pi-host] [package ...]
#
#   pi-host   default ubuntu@192.168.137.13 (or $PI)
#   package   only these ROS packages (default: all eight in ros2_ws/src)
#
# Places files where the run scripts expect them:
#   ros2_ws/src/<pkg>        -> container /root/ros2_ws/src/<pkg>  (= Pi ~/ros2_ws/src, root-owned)
#   robot/scripts/*.sh       -> Pi ~/auto_start.sh, ~/check_devices.sh
#   robot/docker/*           -> Pi ~/ros2_docker/  (rebuild by hand: docker compose build && up -d)
# Stop the running stack first (docs/running.md). Auth: ssh keys or password prompts.
set -euo pipefail
cd "$(dirname "$0")/.."
PI=${1:-${PI:-ubuntu@192.168.137.13}}
shift || true
PKGS=("$@")
[ ${#PKGS[@]} -eq 0 ] && PKGS=(arena_nav delivery_interfaces delivery_nav house_vision mic_capture semantic_map slam_tools voice_command)

echo "== packages -> $PI container ros2_humble: ${PKGS[*]}"
tar -C ros2_ws/src --exclude=__pycache__ --exclude=.pytest_cache -czf - "${PKGS[@]}" | \
  ssh "$PI" "docker exec -i ros2_humble bash -c 'cd /root/ros2_ws/src && rm -rf ${PKGS[*]} && tar xzf -'"

echo "== scripts and docker files"
scp -q robot/scripts/auto_start.sh robot/scripts/check_devices.sh "$PI:~/"
ssh "$PI" 'chmod +x ~/auto_start.sh ~/check_devices.sh && mkdir -p ~/ros2_docker'
scp -q robot/docker/Dockerfile robot/docker/compose.yaml "$PI:~/ros2_docker/"

echo "== colcon build"
ssh "$PI" "docker exec ros2_humble bash -c 'source /opt/ros/humble/setup.bash && cd /root/ros2_ws && colcon build --packages-select ${PKGS[*]} 2>&1 | tail -4'"
echo "done. Start a run with: ssh $PI '~/auto_start.sh true'"
