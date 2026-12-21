#!/bin/bash
# Jetson: start the whole voice stack for a lab run (added 2026-11-19).
#   bash start_voice.sh          start whisper.cpp (if not up) + voice_command_node
#   bash start_voice.sh stop     stop the voice node and whisper.cpp
# The voice node runs in the ROS 2 container (~/ros2_humble/ros2.sh), listens to /audio from
# the Pi's mic_capture, and publishes /voice/command + /voice/transcript (ROS_DOMAIN_ID 30).
# Settings: ~/ros2_ws/src/voice_command/config/voice_command.yaml (Gemini first, Groq backup).
# Logs: /tmp/voice_node.log, /tmp/whisper_cpp.log.
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ "$1" = stop ]; then
  docker exec ros2_humble pkill -f 'voice_command_node' 2>/dev/null
  pkill -x whisper-server; pkill -f 'whisper_cpp_adapter[.]py'
  echo stopped; exit 0
fi
[ -f ~/.config/enee408i/llm_keys.env ] || echo "WARNING: no ~/.config/enee408i/llm_keys.env (cloud LLM will fail)"
if ! pgrep -x whisper-server >/dev/null; then
  bash "$DIR/whisper_cpp/run_whisper_cpp.sh" base.en > /tmp/whisper_start.log 2>&1
  tail -2 /tmp/whisper_start.log
else
  echo "whisper.cpp already running"
fi
if docker exec ros2_humble pgrep -f 'voice_command_node' >/dev/null 2>&1; then
  echo "voice_command_node already running"; exit 0
fi
setsid nohup ~/ros2_humble/ros2.sh "ros2 launch voice_command voice_command.launch.py" \
  </dev/null >/tmp/voice_node.log 2>&1 &
for i in $(seq 30); do
  sleep 1
  grep -q -i -E "ready|listening|started|error|Traceback" /tmp/voice_node.log && break
done
tail -5 /tmp/voice_node.log
