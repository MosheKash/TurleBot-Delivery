# Voice-Controlled Delivery Robot (TurtleBot3 + Jetson)

A TurtleBot3 Burger that **maps an unknown arena by itself**, finds and labels colored houses with
its camera, then **takes spoken delivery orders** ("red, then blue, then purple" … "confirm"),
drives to each house, stops a few centimetres from it without touching it, and returns home.
Final project for ENEE408I at the University of
Maryland, Fall 2026.

<p align="center">
  <img src="docs/images/arena_map.png" width="360" alt="1 cm occupancy map of the arena built by the robot">
  <br><em>A 1 cm map the robot built of the 1.8 m arena on its own: border wall, an interior wall
  and three triangular houses.</em>
</p>

## What it does

1. **Auto-mapping.** Press *Start* in the operator window. The robot explores the walled arena
   with frontier exploration on a live 1 cm lidar map, decides when the map is complete, freezes
   it, and switches to scan-to-map localization (about 150 s in a typical run).
2. **Semantic map.** While it explores, the camera detects red, green, blue and purple houses (HSV),
   and the detections are projected onto the lidar map, so each house becomes a colored object in
   map coordinates.
3. **Voice orders.** A wireless mic streams audio from the Pi to the Jetson, where whisper.cpp
   transcribes it and an LLM (Gemini, with Groq as a fallback) parses it into a structured command.
   The robot reads the order back and waits for "confirm". Mid-run changes ("skip blue", "add
   green", "stop", "resume", "go home", "cancel") work too; "stop" also works offline.
4. **Delivery.** A* on the frozen map to each house, turn to face it, a lidar-guided creep until the
   camera lens is about 5 cm from the face, "Delivered to red.", and on to the next house. After the
   last house it drives home. Every order has a 5-minute limit.

## System overview

```mermaid
flowchart LR
  subgraph Jetson["Jetson Xavier NX"]
    W["whisper.cpp<br/>base.en, CUDA"]
    V["voice_command_node<br/>speech segmenter + LLM parser"]
    W <--> V
  end
  subgraph Pi["TurtleBot3 (Raspberry Pi 4), ROS 2 Humble in Docker"]
    MIC[mic_capture] -->|/audio| V
    V -->|/voice/command| OM[order_manager]
    OM -->|/speech/say| SP[speech_node<br/>espeak-ng]
    OM -->|/delivery_order| MN[mission_node<br/>delivery_nav]
    MN -->|/mission/state, house_done/failed| OM
    MN --> DRV[arena_nav Driver<br/>explore, A*, follow, creep]
    DRV -->|/cmd_vel| TB[turtlebot3_ros]
    LIDAR[LDS-02] --> SN[scan_normalizer<br/>1440 bins + deskew]
    SN --> SLAM[slam_toolbox<br/>1 cm]
    SLAM --> SUP[map_supervisor<br/>complete, freeze]
    SN --> LOC[scan_localizer<br/>map to odom]
    CAM[camera_node] --> HD[house_detector] --> SM[semantic_mapper]
    SM -->|/semantic_map/houses| MN
  end
  OP["Operator laptop<br/>wasd_client.py"] <-->|TCP 8765| BR[wasd_bridge]
  BR --- Pi
```

All three machines are on one Wi-Fi network. The Pi and the Jetson each run a ROS 2 Humble container
on `ROS_DOMAIN_ID=30`, and the operator laptop needs no ROS. The full topic list is in
[docs/architecture.md](docs/architecture.md).

## Repository layout

| Path | Contents |
|---|---|
| [`ros2_ws/src/`](ros2_ws/src) | The ROS 2 packages (below) |
| [`robot/`](robot) | Pi side: Docker image + compose file, `auto_start.sh` (starts the whole stack), device check, netplan example |
| [`jetson/`](jetson) | Jetson side: Docker image + launcher, `inference/` (whisper.cpp server, voice start script, local-LLM and model benchmarks), Python requirements |
| [`operator/`](operator) | Laptop tools: the drive/map window `wasd_client.py`, semantic map viewer, battery monitor, Jetson start/stop |
| [`scripts/`](scripts) | `deploy_pi.sh`, `deploy_jetson.sh` |
| [`results/`](results) | Saved maps, SLAM benchmarks, Jetson model benchmarks, LLM parser evaluations |
| [`data/`](data) | Raw rosbags, camera frames, maps and benchmark inputs (about 660 MB, Git LFS) |
| [`analysis/`](analysis) | One-off research scripts (odometry drift, camera calibration, label replays) |
| [`docs/`](docs) | Setup, running, architecture and per-subsystem write-ups |

### ROS 2 packages

| Package | Runs on | What it does |
|---|---|---|
| [`slam_tools`](ros2_ws/src/slam_tools) | Pi | Launch + config for slam_toolbox, `scan_normalizer` (LDS-02 fix + motion deskew), `map_supervisor` (completeness, freeze), `scan_localizer`, `wasd_bridge` (operator link), SLAM benchmarks |
| [`arena_nav`](ros2_ws/src/arena_nav) | Pi | Pure-Python driver: frontier exploration, Dijkstra/A* planner, path follower with safety checks, house approach; 2-D simulator for tests |
| [`delivery_nav`](ros2_ws/src/delivery_nav) | Pi | Mission state machine: start gating, orders, delivery, auto-home, time limit, cancel |
| [`semantic_map`](ros2_ws/src/semantic_map) | Pi | Projects camera house boxes onto the lidar map and labels objects by color |
| [`house_vision`](ros2_ws/src/house_vision) | Pi | Camera node and HSV house detector |
| [`voice_command`](ros2_ws/src/voice_command) | Jetson + Pi | Speech segmenter, LLM command parser (Jetson); order manager and speech output (Pi) |
| [`mic_capture`](ros2_ws/src/mic_capture) | Pi | USB mic, 48 kHz to 16 kHz, published as `/audio` |
| [`delivery_interfaces`](ros2_ws/src/delivery_interfaces) | both | Shared messages: `VoiceCommand`, `DeliveryOrder`, `DeliveryStop`, `HouseDetection(Array)` |

## Quick start

Full instructions: **[docs/setup.md](docs/setup.md)** (one-time) and **[docs/running.md](docs/running.md)** (a run).

```bash
# one time: build the images on each device (see docs/setup.md), then from this repo:
scripts/deploy_pi.sh ubuntu@<pi-ip>
scripts/deploy_jetson.sh admin@<jetson-ip>

# a run
ssh ubuntu@<pi-ip> '~/auto_start.sh true'        # robot still for 15 s (gyro calibration)
operator/jetson_start.sh start <jetson-ip>        # whisper.cpp + voice node
/usr/bin/python3 operator/wasd_client.py <pi-ip>  # press "Start auto-mapping"
# wait for "The map is done. I am ready for orders.", then say:
#   "Red, then blue, then purple."  ...  "Confirm."
```

Desk tests (no robot, no ROS; Python 3 with numpy, scipy, OpenCV, PyYAML and pytest):

```bash
cd ros2_ws/src
(cd delivery_nav && python -m pytest test)     # mission state machine + voice loop, end to end (38)
(cd voice_command && python -m pytest test)    # command parser, order manager (76)
(cd slam_tools && python -m pytest test)       # map completeness, scan localizer on recorded drives (29)
(cd house_vision && python -m pytest test)     # HSV detector, color classifier (30)
(cd semantic_map/test && python run_tests.py)  # camera projection + labeling
(cd arena_nav/test && python test_driver.py && SIM_GAP=0.05 python sim.py 2)   # driver rules, 2-D simulator (under a minute; "sim.py 20" for the full run)
```

## Results

| | |
|---|---|
| Mapping | 1 cm occupancy grid; walls 1.7 cm thick; every LDS-02 scan processed (≈9 Hz, 75 ms median on the Pi 4) |
| Auto-mapping | Freezes by itself about 150 s after Start; 0 collisions in 160 simulated runs |
| Approach | Simulated lens-to-house gap median 6.5 cm (p10–p90 5.3–12.6 cm) vs. 16.5 cm without the lidar creep |
| Speech-to-text | whisper.cpp base.en on the Jetson GPU; PyTorch Whisper base.en: 436 ms for a 3 s clip |
| Command parsing | Gemini 3.5 Flash-Lite: 69/69 text and 263/264 synthesized-audio test commands, ≈1.3 s median; local Qwen3.5-4B (llama.cpp on the Jetson): 56/58, ≈2.2 s |
| Full run | Mapping, spoken multi-house order, confirm, deliveries and return home, working end to end on the robot (2026-12-08) |

Details and the experiments behind them: [docs/slam.md](docs/slam.md), [docs/navigation.md](docs/navigation.md),
[docs/perception.md](docs/perception.md), [docs/voice.md](docs/voice.md), [docs/jetson.md](docs/jetson.md).
Known limitations: [docs/lessons-learned.md](docs/lessons-learned.md).

## Team

ENEE408I Group 2, University of Maryland, Fall 2026.

- Moshe Kashlinsky
- Ari Burman
- Douglas Dozier

## License

[MIT](LICENSE).
