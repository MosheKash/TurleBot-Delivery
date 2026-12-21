# Jetson Xavier NX

| Path | Goes to (on the Jetson) | What |
|---|---|---|
| `docker/` | `~/ros2_humble/` | ROS 2 Humble desktop image for arm64 + NVIDIA runtime (`Dockerfile`), the container launcher `ros2.sh`, and an rviz config for the TurtleBot (`tb3.rviz`) |
| `inference/` | `~/ENEE408I/` | `start_voice.sh` (voice side of a run), whisper.cpp server, local-LLM tools, model benchmarks and evaluation harnesses |
| `requirements.txt` | | Python venv for the benchmarks (NVIDIA torch wheel first) |
| `llm_keys.env.example` | `~/.config/enee408i/llm_keys.env` | Cloud LLM keys template. Never commit the real file |

The voice ROS package is [`../ros2_ws/src/voice_command`](../ros2_ws/src/voice_command).
`scripts/deploy_jetson.sh` copies all of this and builds. Details and benchmark numbers:
[docs/jetson.md](../docs/jetson.md), [docs/voice.md](../docs/voice.md).
