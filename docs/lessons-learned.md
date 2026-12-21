# Lessons learned and known issues

## Hardware

- **Battery.** Below about 11.5 V the OpenCR browns out under motor load: `turtlebot3_ros` logs
  `There is no status packet!`, then dies with `*** stack smashing detected ***`, sooner on every
  restart. A charger plugged into the battery is not enough. After a few crashes the OpenCR stopped
  answering until it was power-cycled. Drive at 12.0 V or more.
- **Gyro calibration.** `turtlebot3_ros` calibrates the gyro for about 15 s at start. Moving the robot
  then made the heading drift at 31°/s.
- **LDS-02 quirks.** Variable beam count per revolution, stamps at the end of the revolution,
  last index measured first, 0° pointing backwards, blind under about 12–16 cm. See [slam.md](slam.md).
- **USB.** The mic receiver and speaker share a hub; the speaker disconnects at high volume.
- **SD card.** The Pi's 16 GB card was ~90% full. Rosbags fill it fast; delete old ones before a lab day.

## Software

- **Shared PID namespace.** The Pi container runs with `pid: host`, so `pkill -f <pattern>` run via
  `ssh ... 'docker exec ...'` also matches and kills your own SSH session's shell. Use bracket
  patterns (`pkill -f '[w]asd_bridge'`) and run `stop_all.sh` in its own SSH call. rclpy nodes ignore
  SIGTERM; use `pkill -9`. Container processes are root, so stop them via `docker exec`.
- Killing a launch with SIGINT can leave `turtlebot3_ros` orphaned and holding `/dev/ttyACM0`; a
  second bringup then fights it. Check `pgrep` before relaunching.
- `turtlebot3_state_publisher.launch.py` crashes on its own in Humble (`launch configuration
  'namespace' does not exist`); `robot.launch.py` includes it correctly.
- slam_toolbox 2.6.10 has no reset service; the bridge restarts the node to clear the map.
- `ros2 topic hz` in Humble has no QoS flags, and the ROS daemon goes stale after network changes;
  use `--no-daemon` or a small rclpy probe. New CLI processes need a few seconds for DDS discovery.
- `ros2 bag play --start-offset` skips `/tf_static` recorded earlier.
- `set -u` breaks `source /opt/ros/humble/setup.bash`.
- Files and tars made on Windows have CRLF endings and read-only directories: `sed -i 's/\r$//'`,
  and extract with `--delay-directory-restore --no-same-permissions`.
- **Tk over `ssh -Y` to XWayland is unusable** (seconds per frame; `create_image` never returns).
  rviz2 and rqt are fine. That is why the operator window is a local client talking TCP to the robot.
- Nodes started during a Wi-Fi dropout can come up silently broken (e.g. no odometry at 0% CPU).
  A clean stop and relaunch fixes it.

## Networking

- Phone or laptop hotspots are the weak link. A busy 2.4 GHz laptop hotspot gave 400–800 ms
  pings with full dropouts; an iPhone hotspot gave about 60 ms and no loss.
- The Pi's Wi-Fi power save is on by default and comes back after every reboot.
- Android hotspots in WPA2/WPA3 mixed mode reject the Jetson's Realtek adapter.

## Open issues at the end of the semester

- **Heading drift is uncorrected while mapping.** The map is odometry-only (2–4° per lap). A live
  scan-to-growing-map node publishing `map→odom` would fix the smeared walls; offline it kept 98–100% of
  points within 3 cm. It was estimated at a few hours of work and not built.
- Per-house stop gaps and the full-stack CPU load on the Pi were never measured on the robot (only in
  simulation).
- Exploration occasionally ends with the map not frozen.
- Only one house per color is supported; house numbers are ignored.
- The Jetson sits beside the arena on Wi-Fi. Mounting it on the robot (Ethernet to the Pi,
  buck-boost power) was planned but not done.
- The voice parser needs internet for anything beyond "stop", plain color lists and yes/no, unless a
  local LLM is configured.
