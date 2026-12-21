# Running a delivery

Assumes [setup.md](setup.md) is done and the code is deployed (`scripts/deploy_pi.sh`,
`scripts/deploy_jetson.sh`).

## Before a run

1. **Battery ≥ 12.0 V.** With the stack stopped:
   `docker exec ros2_humble python3 /root/ros2_ws/src/slam_tools/scripts/opencr_voltage.py` on the Pi.
   With it running: `ros2 topic echo --once /battery_state`. `operator/battery_ticker.py` shows a live
   graph on the laptop.
2. After a Pi reboot: `sudo iw dev wlan0 set power_save off`.
3. Devices: `~/check_devices.sh` on the Pi (OpenCR, lidar, camera, mic receiver, speaker).
4. Turn on the **wireless mic transmitter**. If it is off, `mic.log` says "Mic is sending digital silence".
5. Put the robot at its start spot. **This spot becomes home.**

## Start

```bash
# 1. Pi: the whole robot stack. Do not touch the robot for ~15 s (gyro calibration).
ssh ubuntu@<pi-ip> '~/auto_start.sh true'

# 2. Laptop: the Jetson's voice side (whisper.cpp + voice_command_node)
operator/jetson_start.sh start <jetson-ip>        # also: status, stop

# 3. Laptop: the operator window
/usr/bin/python3 operator/wasd_client.py <pi-ip>
```

`auto_start.sh true` starts, staggered over ~35 s in the `ros2_humble` container: the TurtleBot
bringup, `scan_normalizer`, slam_toolbox, `scan_localizer`, `map_supervisor`, `wasd_bridge`, the
camera + house detector + semantic mapper, `mission_node` (delivery_nav), `mic_capture`,
`order_manager` + `speech_node`, and `cam_level.py` (sets camera exposure and gain for the room).

| Argument | Effect |
|---|---|
| `~/auto_start.sh true` | Full run. Nothing moves until *Start auto-mapping* is pressed |
| `~/auto_start.sh false` | Everything runs, but the driver never moves (Start fails "driver not enabled") |
| `~/auto_start.sh true 0` | Mapping only, with arena_nav's `explore_node` instead of the mission |

Only one node may drive (`/cmd_vel`): the script starts `mission_node` **or** `explore_node`, never both.

## The run

1. In the window, press **Start auto-mapping** (it asks to confirm). The robot turns in place,
   creeps forward, and explores. The status bar goes MAPPING → MAP COMPLETE → MAP FROZEN → DONE.
   Orders are refused meanwhile ("I am still mapping the arena. Please wait.").
2. About 150 s later the speaker says **"The map is done. I am ready for orders."**
3. Say the whole order in one breath: **"Red, then blue, then purple."** The robot reads it back.
   Say **"Confirm."** (Colors said one at a time become separate new orders.)
4. It drives to each house in order, stops about 5 cm from it, waits 3 s, says "Delivered to red.",
   backs up 10 cm and continues. After the last house it says "I am home."

Voice commands during a run (changes to the order need "confirm"; stop and resume act at once):

| Say | Effect |
|---|---|
| "Skip blue" / "Add green" | Change the remaining order |
| "Stop" / "Resume" | Halt in place / continue. "Stop" is a keyword and works without internet |
| "Go home" | Abandon the order and drive home |
| "Cancel" | Stop in place, clear the order, wait for a new one (does not go home) |
| "Status" | Say what it is doing |

Rules the mission follows:
- **5-minute limit per order** (`time_limit_s: 300`): the clock starts when an order begins, keeps
  running through order changes, and pauses while stopped. At the limit: "Time is up. Going home."
- Unreachable house: "I cannot reach the red house.", then the next one. A color not on the map:
  "I could not find the red house."
- Any drive key or Space in the window takes over at once (counts as "stop"; say "resume").
- **N** (Clear SLAM map) starts a fresh run: the map, home and any order are dropped and it waits
  for *Start* again. Press N before re-running after a freeze, a failure, or moving the robot by hand.

**Closing the window or losing Wi-Fi does not stop self-driving.** `wasd_bridge` stops the robot
0.3 s after manual commands stop, and the driver refuses to move unless the bridge reports
"not manual" every second. Keep someone next to the power switch anyway.

## Operator window keys

W/A/S/D drive (they combine; Shift doubles speed, +/- changes it), Space stops, M saves the map on
the Pi (`~/ros2_ws/maps/`), N clears the SLAM map, R clears the trail, mouse wheel zooms, drag
pans, F fits, C follows the robot, Esc quits. The right side shows the camera with detection boxes.
The bridge serves **one** client at a time: a second connection kicks the first.

## Stop

```bash
ssh ubuntu@<pi-ip> 'docker exec ros2_humble bash /root/ros2_ws/src/slam_tools/scripts/stop_all.sh'
operator/jetson_start.sh stop <jetson-ip>
```

Run `stop_all.sh` in its own SSH call (see [lessons-learned.md](lessons-learned.md) on `pkill` and
the shared PID namespace).

## Logs

- Pi: `~/ros2_ws/{slam,mission,order_manager,mic,vision,wasd_bridge,cam_level}.log`; maps saved at
  the freeze in `~/ros2_ws/maps/auto_<time>.{pgm,yaml}`; recordings (window's Record button) in
  `~/ros2_ws/bags/`.
- Jetson: `/tmp/voice_node.log`, `/tmp/whisper_cpp.log`, `/tmp/whisper_adapter.log`.

## Testing without voice

Typed orders, from any shell in the Pi container:

```bash
ros2 topic pub --once /voice/command delivery_interfaces/msg/VoiceCommand \
  "{intent: new_order, stops: [{color: red, number: -1}, {color: blue, number: -1}], position: -1, source: test}"
ros2 topic pub --once /voice/command delivery_interfaces/msg/VoiceCommand "{intent: confirm, source: test}"
```

`/voice/text_input` (String) on the Jetson feeds typed sentences through the LLM parser.
With `driver: fake` in `delivery_nav.yaml` the mission runs without moving.

## Debugging tools on the Pi

- `slam_tools/scripts/automap/gy.py`: gyro rates (must be about 0 at rest; handling the robot during
  calibration made the heading spin at 31°/s).
- `slam_tools/scripts/automap/probe.py`: which topics are publishing.
- `ros2 run slam_tools slam_bench --duration 60`: SLAM rate, latency and CPU while driving.
- `operator/ros2_gui.sh rviz2` or `rqt_graph`: GUIs from the Pi's container on the laptop.
