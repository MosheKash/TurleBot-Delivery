# Setup

One-time setup for the three machines. After this, [running.md](running.md) covers a run.

## Hardware

| Part | Notes |
|---|---|
| TurtleBot3 Burger | Raspberry Pi 4 Model B, OpenCR 1.0, **LDS-02** lidar (`ld08_driver`), 11.1 V LiPo |
| USB camera | Mounted at the front, about 12 cm ahead of the wheel axle (`/dev/video0`) |
| Wireless mic | USB receiver on the Pi (48 kHz). Receiver and speaker share a USB hub |
| USB speaker | Jieli "UACDemoV1.0", 48 kHz stereo (`plughw:CARD=UACDemoV10,DEV=0`) |
| NVIDIA Jetson Xavier NX | Dev kit, JetPack 5.1.x (L4T R35.6), CUDA 11.4. Sits next to the arena on Wi-Fi |
| Operator laptop | Any Linux machine with Python 3 + Tk; no ROS needed |

The Pi has 4 USB ports: OpenCR, lidar, camera, and the hub with mic receiver + speaker.
`robot/scripts/check_devices.sh` checks all five (exit code = number missing).

Arena: about 1.83 m × 1.83 m (6 ft), a 30 cm cardboard border (the lidar plane is about 25 cm
high), four triangular-prism houses (faces 19, 19 and 26.7 cm, 35.6 cm tall) colored red, green,
blue and purple, plus straight cardboard wall sections as obstacles.

## Network

All three machines must be on one network with the Pi and the Jetson at fixed addresses. We used
phone and laptop hotspots, with the Pi at `.13` and the Jetson at `.14` on each, e.g.
`192.168.137.13` / `.14` on a Windows Mobile Hotspot.

- **Pi:** netplan. Add the Wi-Fi network and a static address next to DHCP; see
  [`robot/netplan/90-robot-wifi.yaml.example`](../robot/netplan/90-robot-wifi.yaml.example). Turn Wi-Fi
  power save off after every boot (`sudo iw dev wlan0 set power_save off`); with it on, latency
  spikes stall the operator link.
- **Jetson:** NetworkManager, e.g.
  `sudo nmcli con mod <ssid> ipv4.method manual ipv4.addresses 192.168.137.14/24 ipv4.gateway 192.168.137.1 ipv4.dns 192.168.137.1`.
  The Jetson needs **internet access** for the cloud LLM. Its Realtek RTL8822CE driver cannot join
  WPA2/WPA3 mixed-mode hotspots (association rejected, status 13): set the hotspot to WPA2-Personal.
- Hotspots that are overloaded or on a busy 2.4 GHz channel gave us 400–800 ms pings and dropouts.
  An iPhone hotspot was the most reliable.

## Raspberry Pi (robot)

Ubuntu 20.04 (the stock TurtleBot3 image, ROS 1 Noetic on the host). Everything of ours runs in a
**ROS 2 Humble Docker container** (Ubuntu 22.04) next to it.

1. Install Docker, then copy [`robot/docker/`](../robot/docker) to `~/ros2_docker/` and build:
   ```bash
   cd ~/ros2_docker && docker compose build && docker compose up -d   # about 15 min on the Pi
   ```
   This gives the `ros2-humble-tb3` image and a container `ros2_humble` that starts on boot
   (`restart: unless-stopped`), with host networking, PID and IPC, `/dev` mounted, and
   `~/ros2_ws` mounted at `/root/ros2_ws`. It contains the TurtleBot3 bringup, the LDS-02 driver,
   slam_toolbox, nav2_map_server, espeak-ng, ALSA tools, rviz2 and rqt.
2. From the laptop: `scripts/deploy_pi.sh ubuntu@<pi-ip>`. It copies the eight packages into the
   container's workspace, `auto_start.sh` and `check_devices.sh` into `~`, and runs `colcon build`.
3. If the bringup cannot talk to the OpenCR at all, reflash its firmware with ROBOTIS's
   `opencr_update` tool (model `burger`) before suspecting the code.
4. Check the battery without ROS:
   `docker exec ros2_humble python3 /root/ros2_ws/src/slam_tools/scripts/opencr_voltage.py`
   (Dynamixel protocol 2.0 to the OpenCR, register 42). Full is 12.6 V; drive only at **12.0 V or
   more**. Below about 11.5 V the OpenCR browns out under motor load (`There is no status packet`,
   then `stack smashing detected`).
5. Disk: the 16 GB SD card was about 90% full with the image built. Rosbags in `~/ros2_ws/bags`
   fill it quickly; recording refuses to start below 700 MB free.

Host notes: the stock `~/.bashrc` sets `LDS_MODEL=LDS-01`, which is wrong for this robot. It only
matters for ROS 1, since the container sets `LDS_MODEL=LDS-02`. ROS 1 and ROS 2 share `/dev/ttyACM0` and
`/dev/ttyUSB0`, so never run two bringups at once.

## Jetson Xavier NX (inference)

1. **Power mode:** `sudo nvpmodel -m 8 && sudo jetson_clocks` (20 W, 6 cores; not persistent).
2. **Docker + NVIDIA runtime:** `docker.io`, `nvidia-container-toolkit`, `nvidia-docker2` from the
   L4T apt repo; set `"default-runtime": "nvidia"` in `/etc/docker/daemon.json`. Add your user to
   the `docker` group.
3. **ROS 2 image:** copy [`jetson/docker/`](../jetson/docker) to `~/ros2_humble/` and build
   (about 30 min the first time; there is no buildx, so it uses the legacy builder):
   ```bash
   cd ~/ros2_humble && docker build -t ros2-humble:desktop .
   ```
   Do not use `osrf/ros:humble-desktop`: it is amd64 only. `~/ros2_humble/ros2.sh [cmd]` starts the
   container (or execs into it) with host networking, `~/ros2_ws` at `/ros2_ws`, X forwarding and
   `~/.config/enee408i` mounted read-only.
4. **whisper.cpp** (the speech recognizer used in runs):
   ```bash
   bash ~/ENEE408I/whisper_cpp/setup_whisper_cpp.sh   # CUDA build for sm_72 + ggml-base.en.bin
   ```
   Needs `cuda-nvcc-11-4`, `cmake` and `ninja`. We built commit
   `5922450fbce1ed9d1648babd0d5ac4520055b436` of github.com/ggml-org/whisper.cpp. We started it at boot
   from cron, e.g. `@reboot bash ~/ENEE408I/whisper_cpp/run_whisper_cpp.sh base.en`
   (`start_voice.sh` also starts it if it is not running).
5. **LLM keys:** copy [`jetson/llm_keys.env.example`](../jetson/llm_keys.env.example) to
   `~/.config/enee408i/llm_keys.env` (`chmod 600`) and fill in free-tier Gemini and Groq keys.
6. From the laptop: `scripts/deploy_jetson.sh admin@<jetson-ip>`. It copies `jetson/inference/` to
   `~/ENEE408I/` and the voice packages to `~/ros2_ws/src`, and builds them.

Optional, only for the benchmarks in `jetson/inference/`:
- Python venv with NVIDIA's torch wheel and [`jetson/requirements.txt`](../jetson/requirements.txt)
  (**never** `pip install torch` from PyPI on the Jetson: that is a CPU-only build).
- Model weights (all public): Whisper `tiny.en`/`base.en`/`small.en` (download automatically on
  first use into `~/.cache/whisper`), CLIPSeg `CIDAS/clipseg-rd64-refined` (Hugging Face),
  Vosk `vosk-model-small-en-us-0.15` (`setup_vosk.sh`).
- Local LLMs: `llm/setup_llm.sh` builds llama.cpp with CUDA (we used commit
  `6023692b1e13a6d4ee6b93f989c4713e474e6165`) and downloads the Qwen2.5 and Llama 3.2 GGUFs;
  `llm/queue_q35.sh` fetches Qwen3.5-4B. `llm/run_server.sh` serves one on port 8080. Set
  `llm_url: http://127.0.0.1:8080` in `voice_command.yaml` to use it instead of the cloud.

## Operator laptop

- Python 3 with Tk (`/usr/bin/python3` on most distros; some conda builds of Tk show only one font).
- SSH access to the Pi and the Jetson. SSH keys are easiest; `operator/jetson_start.sh` also reads
  `JETSON_PASSWORD`, and `operator/battery_ticker.py` reads `TB_PW`.
- No ROS. For rviz2/rqt, `operator/ros2_gui.sh` and `operator/jetson_ros2.sh` open them in the
  devices' containers with X forwarding (`ssh -Y`). Do not forward Tk windows this way: Tk over
  forwarded XWayland stalls for seconds per frame. That is why the operator window is a local
  client talking TCP to `wasd_bridge` on the Pi.
