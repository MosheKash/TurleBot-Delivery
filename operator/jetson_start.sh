#!/usr/bin/env bash
# Start/stop the Jetson's half of the voice pipeline FROM THE DEV MACHINE.
#
#   operator/jetson_start.sh [start|stop|status] [jetson-ip]
#
# It SSHes to the Jetson (user $JETSON_USER, default admin) and runs the Jetson's own script
# ~/ENEE408I/start_voice.sh (repo: jetson/inference/start_voice.sh), which does the work:
#   - whisper.cpp base.en on 127.0.0.1:8091 + whisper_cpp_adapter.py on 127.0.0.1:8090 (same HTTP
#     API as jetson/inference/llm/whisper_server.py; voice_command.yaml: recognizer http, whisper_url :8090).
#     A cron @reboot line normally starts these at boot; start_voice.sh starts them if not up.
#   - `ros2 launch voice_command voice_command.launch.py` in the ROS 2 container
#     (~/ros2_humble/ros2.sh, container ros2_humble, ROS_DOMAIN_ID 30): /audio -> /voice/command.
# Logs on the Jetson: /tmp/voice_node.log, /tmp/whisper_cpp.log, /tmp/whisper_adapter.log.
# Cloud LLM keys: ~/.config/enee408i/llm_keys.env on the Jetson (mounted into the container).
#
# The Pi side (mic_capture, order_manager, speech_node, mission) is started by ~/auto_start.sh.
# Jetson address: argument, else $JETSON, else the first of the known .14 addresses that answers.
set -u
ACTION=${1:-start}
case "$ACTION" in start|stop|status) ;; *) echo "usage: $0 [start|stop|status] [jetson-ip]"; exit 2;; esac

HOST=${2:-${JETSON:-}}
if [ -z "$HOST" ]; then
  for h in 192.168.137.14 172.20.10.14 10.40.8.14; do
    if ping -c 1 -W 1 "$h" >/dev/null 2>&1; then HOST=$h; break; fi
  done
  [ -z "$HOST" ] && { echo "Jetson not reachable (tried 192.168.137.14 172.20.10.14 10.40.8.14)"; exit 1; }
fi

# Auth: SSH keys, or a password prompt. Set JETSON_PASSWORD to answer the prompt automatically.
USER_AT="${JETSON_USER:-admin}@$HOST"
SSH_ENV=()
if [ -n "${JETSON_PASSWORD:-}" ]; then
  ASK=$(mktemp "${TMPDIR:-/tmp}/jpw.XXXXXX")
  trap 'rm -f "$ASK"' EXIT
  printf '#!/bin/sh\nprintf "%%s\\n" "$JETSON_PASSWORD"\n' > "$ASK"
  chmod 700 "$ASK"
  SSH_ENV=(SSH_ASKPASS="$ASK" SSH_ASKPASS_REQUIRE=force)
fi

case "$ACTION" in
  start)  REMOTE='bash ~/ENEE408I/start_voice.sh' ;;
  stop)   REMOTE='bash ~/ENEE408I/start_voice.sh stop' ;;
  status) REMOTE='
    echo -n "whisper.cpp:  "; pgrep -x whisper-server >/dev/null && echo running || echo DOWN
    echo -n "adapter 8090: "; python3 -c "import urllib.request; print(urllib.request.urlopen(\"http://127.0.0.1:8090/health\", timeout=2).read().decode())" 2>/dev/null || echo DOWN
    echo -n "container:    "; docker ps --format "{{.Names}} {{.Status}}" -f name=^ros2_humble$ | grep . || echo "not running"
    echo -n "voice node:   "; pgrep -f "[v]oice_command/voice_command_node" >/dev/null && echo running || echo DOWN
    echo "--- /tmp/voice_node.log (tail)"; tail -5 /tmp/voice_node.log 2>/dev/null' ;;
esac

echo "Jetson $HOST: $ACTION"
env "${SSH_ENV[@]}" ssh -o ConnectTimeout=8 "$USER_AT" "$REMOTE" 2>&1 \
  | grep -v -i -E 'post-quantum|upgraded|vulnerable|openssh.com/pq'
