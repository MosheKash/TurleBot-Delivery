#!/usr/bin/env bash
# Copy the Jetson code from this repo to the Jetson and build the voice packages.
#
#   scripts/deploy_jetson.sh [jetson-host]      default admin@192.168.137.14 (or $JETSON)
#
# Places files where the scripts expect them:
#   jetson/inference/          -> ~/ENEE408I/        (start_voice.sh, whisper_cpp/, llm/, benchmarks)
#   jetson/docker/             -> ~/ros2_humble/     (Dockerfile, ros2.sh, tb3.rviz)
#   ros2_ws/src/{voice_command,delivery_interfaces} -> ~/ros2_ws/src/  (mounted at /ros2_ws)
# Then builds them with a one-off container of the ros2-humble:desktop image.
# First-time setup (Docker image, whisper.cpp, API keys) is in docs/setup.md.
set -euo pipefail
cd "$(dirname "$0")/.."
J=${1:-${JETSON:-admin@192.168.137.14}}
PKGS=(voice_command delivery_interfaces)

echo "== inference scripts -> $J:~/ENEE408I/"
rsync -a --exclude=__pycache__ jetson/inference/ "$J:ENEE408I/"
echo "== docker files -> $J:~/ros2_humble/"
rsync -a jetson/docker/ "$J:ros2_humble/"
ssh "$J" 'chmod +x ~/ros2_humble/ros2.sh ~/ENEE408I/*.sh ~/ENEE408I/*/*.sh; mkdir -p ~/ros2_ws/src'

echo "== packages -> $J:~/ros2_ws/src: ${PKGS[*]}"
tar -C ros2_ws/src --exclude=__pycache__ --exclude=.pytest_cache -czf - "${PKGS[@]}" | \
  ssh "$J" "docker run --rm -i -v \$HOME/ros2_ws:/ros2_ws ros2-humble:desktop bash -c \
    'cd /ros2_ws/src && rm -rf ${PKGS[*]} && tar xzf - && source /opt/ros/humble/setup.bash && \
     cd /ros2_ws && colcon build --symlink-install --packages-select ${PKGS[*]} 2>&1 | tail -4'"
echo "done. Start the voice side with: operator/jetson_start.sh start"
