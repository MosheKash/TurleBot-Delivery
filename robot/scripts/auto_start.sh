#!/bin/bash
# auto_start.sh <true|false> [mission 1|0]   (is self-driving enabled). Nothing moves until the
# window's button. Keep the robot still for ~15 s after starting (gyro calibration in the bringup).
#   ~/auto_start.sh true          mapping + orders: delivery_nav mission_node drives (default)
#   ~/auto_start.sh true 0        mapping only: arena_nav explore_node drives, as before 2026-12-08
#   MISSION=0 ~/auto_start.sh true   same as the line above
# Only ONE driver may publish /cmd_vel, so it starts mission_node OR explore_node, never both;
# $1 goes to whichever runs as its `enabled` parameter.
# Also starts the Pi's voice side: mic_capture (/audio to the Jetson) and order_manager + speech_node
# (/voice/command from the Jetson -> /delivery_order, /speech/say -> speaker). The Jetson's half
# (whisper.cpp + voice_command_node) is started from the dev machine: operator/jetson_start.sh (in the repo).
# Logs: /root/ros2_ws/*.log in the container (= ~/ros2_ws/*.log on the Pi).
# Stop: docker exec ros2_humble bash /root/ros2_ws/src/slam_tools/scripts/stop_all.sh
ENABLED=${1:-false}
MISSION=${2:-${MISSION:-1}}
case "$ENABLED" in true|false) ;; *) echo "usage: $0 <true|false> [1|0]"; exit 2;; esac
case "$MISSION" in 1|0) ;; *) echo "usage: $0 <true|false> [1|0]  (1 = mission_node, 0 = explore_node)"; exit 2;; esac

docker exec -d ros2_humble bash -ic "ros2 launch slam_tools slam.launch.py auto:=true > /root/ros2_ws/slam.log 2>&1"
docker exec -d ros2_humble bash -ic "sleep 18; ros2 run slam_tools wasd_bridge > /root/ros2_ws/wasd_bridge.log 2>&1"
docker exec -d ros2_humble bash -ic "sleep 19; ros2 launch semantic_map semantic_all.launch.py > /root/ros2_ws/vision.log 2>&1"
if [ "$MISSION" = 1 ]; then
  # delivery_nav config (driver: arena, houses_source: semantic) explores on the window's button,
  # then serves /delivery_order after the map freezes.
  docker exec -d ros2_humble bash -ic "sleep 21; ros2 launch delivery_nav delivery_nav.launch.py enabled:=$ENABLED > /root/ros2_ws/mission.log 2>&1"
  echo "driver: delivery_nav mission_node (enabled:=$ENABLED), log ~/ros2_ws/mission.log"
else
  docker exec -d ros2_humble bash -ic "sleep 21; ros2 run arena_nav explore_node --ros-args -p enabled:=$ENABLED > /root/ros2_ws/explore.log 2>&1"
  echo "driver: arena_nav explore_node (enabled:=$ENABLED), log ~/ros2_ws/explore.log"
fi
# Voice, Pi side (moves nothing). After the bringup's calibration, so startup load stays spread out.
docker exec -d ros2_humble bash -ic "sleep 24; ros2 launch mic_capture mic.launch.py > /root/ros2_ws/mic.log 2>&1"
docker exec -d ros2_humble bash -ic "sleep 26; ros2 launch voice_command order_manager.launch.py > /root/ros2_ws/order_manager.log 2>&1"
# After camera_node locks its colors: set gain/exposure so the arena walls are as bright as in the
# room the detector was tuned in (fixed gain 200 overexposed a bright room on 2026-12-08: no labels).
# Result in ~/ros2_ws/cam_level.log ("LEVEL ok exposure E gain G ...").
docker exec -d ros2_humble bash -ic "sleep 35; python3 /root/ros2_ws/src/slam_tools/scripts/automap/cam_level.py > /root/ros2_ws/cam_level.log 2>&1"
echo "started; keep the robot still for 15 s (gyro calibration)"
