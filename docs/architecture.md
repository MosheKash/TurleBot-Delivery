# Architecture

## Machines

| Machine | Runs |
|---|---|
| TurtleBot3 Burger (Raspberry Pi 4, Ubuntu 20.04) | ROS 2 Humble in Docker: bringup, SLAM, localization, navigation, mission, camera + vision, mic capture, order manager, speech |
| Jetson Xavier NX (JetPack 5.1) | whisper.cpp on the GPU (host), `voice_command_node` in a ROS 2 Humble container |
| Operator laptop | `operator/wasd_client.py` (Tk, no ROS) over TCP to `wasd_bridge` |

The Pi and the Jetson use DDS over Wi-Fi with `ROS_DOMAIN_ID=30`. The Jetson also needs internet
access for the cloud LLM.

## Data flow

```
 Jetson                                                 Pi (container ros2_humble)
 ──────                                                 ──────────────────────────
 whisper.cpp (host, :8091) + adapter (:8090)            mic_capture ──/audio──────────────────────┐
 voice_command_node  <──/audio───────────────────────────────────────────────────────────────────┘
   │ segmenter → whisper → keyword/rules → LLM          speech_node <──/speech/say── order_manager
   │ /voice/command, /voice/transcript                     │ /speech/speaking ──> voice_command_node (mutes mic)
   └──────────────/voice/command──────────────────────> order_manager_node
                                                          │ /delivery_order (latched, full remaining order)
                                                          │ /mission/control (stop | resume | return_home)
   /mission/context <── order_manager (LLM context)       v
                                                        mission_node (delivery_nav)
                                                          │ arena_nav.Driver ── /cmd_vel ──> turtlebot3_ros
                                                          │ reads /semantic_map/houses, /slam/*, /scan_fixed
                                                          │ publishes /mission/state, /mission/house_done,
                                                          │           /mission/house_failed ──> order_manager
 slam.launch.py auto:=true: turtlebot3 bringup, ld08_driver, scan_normalizer (/scan_fixed),
   slam_toolbox (/map), scan_localizer (map→odom after the freeze), map_supervisor (/slam/frozen)
 semantic_all.launch.py: camera_node, house_detector_node (/vision/houses), semantic_mapper
 wasd_bridge: operator window over TCP 8765; /drive/manual heartbeat; /slam/map_reset; /arena/explore
```

## Topics that cross package boundaries

| Topic | Type | QoS | From → to | Notes |
|---|---|---|---|---|
| `/audio` | `audio_common_msgs/AudioDataStamped` | default | mic_capture (Pi) → voice_command_node (Jetson) | 16 kHz S16LE mono, 100 ms chunks, ~32 KB/s |
| `/voice/command` | `delivery_interfaces/VoiceCommand` | depth 10 | voice_command_node → order_manager | intents below |
| `/voice/transcript` | String | depth 10 | voice_command_node | logging only |
| `/voice/text_input` | String | depth 10 | anyone → voice_command_node | typed test input |
| `/speech/say` | String | depth 10 | order_manager, voice_command_node → speech_node | USB speaker via espeak-ng |
| `/speech/speaking` | Bool | latched | speech_node → voice_command_node | mic ignored while true |
| `/mission/context` | String | latched | order_manager → voice_command_node | state text given to the LLM |
| `/delivery_order` | `delivery_interfaces/DeliveryOrder` | reliable, transient-local, depth 1 | order_manager → mission_node | full remaining order; empty = none |
| `/mission/control` | String | depth 10 | order_manager → mission_node | `stop` \| `resume` \| `return_home` |
| `/mission/state` | String | latched | mission_node → order_manager | `mapping` \| `idle` \| `driving` \| `delivering` \| `going_home` \| `stopped` |
| `/mission/house_done` | `delivery_interfaces/DeliveryStop` | depth 10 | mission_node → order_manager | the stop exactly as received |
| `/mission/house_failed` | String (JSON) | depth 10 | mission_node → order_manager | `{"color","number","reason"}`: `unreachable`, `no_such_house`, `time_limit` |
| `/arena/explore` | Empty | depth 1 | wasd_bridge (Start button) → mission_node | starts mapping |
| `/arena/status` | String (JSON) | latched, 2 Hz | mission_node → wasd_bridge | driver + mission state for the window |
| `/drive/manual` | Bool | latched, re-sent at 1 Hz | wasd_bridge → arena_nav | driver refuses to move unless `false` within 3 s |
| `/slam/map_reset` | Empty | reliable, depth 1 | wasd_bridge (N) → everyone | drop map, home and order |
| `/slam/frozen` | Bool | latched | map_supervisor → arena_nav, scan_localizer | |
| `/slam/map_status` | String (JSON) | latched | map_supervisor → arena_nav, window | completeness, stop request |
| `/slam/localizer_status` | String (JSON) | 2 Hz | scan_localizer → arena_nav | |
| `/scan_fixed` | LaserScan | sensor QoS | scan_normalizer → SLAM, nav, mapper | 1440 bins, deskewed |
| `/map` | OccupancyGrid | reliable, transient-local | slam_toolbox | 1 cm |
| `/vision/houses` | `delivery_interfaces/HouseDetectionArray` | depth 10 | house_detector → semantic_mapper | ~5 Hz |
| `/semantic_map/houses` | String (JSON list) | latched | semantic_mapper → mission_node | `[{"color","x","y","w","h"}]` in map metres |
| `/cmd_vel` | Twist | | arena_nav driver, wasd_bridge → turtlebot3_ros | one self-driving owner at a time |

`VoiceCommand` intents: `new_order`, `add_stops`, `remove_stop`, `cancel_order`, `stop`, `resume`,
`return_home`, `confirm`, `deny`, `status`. Only `order_manager` reads them.

`map→odom` is owned by `scan_localizer`: identity while mapping (odometry-only SLAM), corrected by
scan-to-map matching after the freeze. slam_toolbox is set to `transform_publish_period: 0`.

## How the order manager reacts to the mission

- `mapping` (or `/slam/map_reset`): drop the order; while mapping, new orders get "I am still
  mapping the arena. Please wait." Stop and resume still work.
- First state after mapping: "The map is done. I am ready for orders."
- `house_done`: remove that stop, republish the remaining order, "Delivered to red."
- `house_failed`: remove it, then "I cannot reach the red house." / "I could not find the red house."
  / "Time is up. Going home."
- `going_home` then `idle`: "I am home."
- If no `/mission/state` was ever received (navigation not running), it accepts everything, which is
  useful for testing voice alone.

## Design rules

- **Algorithms are pure Python, ROS nodes are thin wrappers.** `mission_core`, `runner`,
  `arena_nav.driver/planner/explore/follow`, `map_complete`, `scan_localizer_core`, `semantic_map.core`,
  `order_manager_core` and `command_parser` import no ROS, so they are unit tested and simulated on a
  laptop. Code that runs on the Pi uses only numpy and the standard library (no scipy).
- **Nothing moves at launch.** Self-driving needs `enabled:=true`, a press of *Start*, and a live
  "not manual" heartbeat from the bridge. The operator's keys always win.
- **One driver.** `mission_node` and `explore_node` each own an `arena_nav.Driver`; only one runs.
- **Zero on exit.** Every driver exit path publishes a zero `/cmd_vel`.
- Motion caps: 0.12 m/s and 0.8 rad/s.
