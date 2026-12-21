#!/usr/bin/env bash
# Stop every ROS 2 launch/bringup/SLAM/mission/voice process in the container (run inside it,
# in its own SSH call: docker exec ros2_humble bash /root/ros2_ws/src/slam_tools/scripts/stop_all.sh).
# The [x] bracket trick keeps pkill from matching its own command line (and, since the container
# shares the host's PID namespace, the SSH session's command line too).
# Drivers (mission_node, explore_node) go first, while wasd_bridge is still up to stop the robot.
DRIVERS='[m]ission_node|[e]xplore_node'
NODES='[t]urtlebot3_ros|[l]d08_driver|[a]sync_slam_toolbox_node|[s]can_normalizer|[r]obot_state_publisher|[w]asd_bridge'
NODES="$NODES|[o]rder_manager_node|[s]peech_node|[m]ic_publisher"
pkill -INT -f "$DRIVERS"
sleep 1
pkill -9 -f "$DRIVERS"
# wasd_bridge's dead-man stops the robot 0.6 s after /cmd_vel goes silent while moving; let it
sleep 1
pkill -INT -f '[r]os2 launch'
pkill -INT -f '[s]lam_tools/(wasd_drive|wasd_bridge|slam_bench|scan_normalizer)'
sleep 4
# rclpy nodes often ignore SIGINT/SIGTERM: -9 whatever is left
pkill -9 -f "$DRIVERS|$NODES"
pgrep -af "$DRIVERS|$NODES" || echo "all stopped"
