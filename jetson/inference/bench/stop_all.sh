#!/bin/bash
# Stop every benchmark process (servers, workers, logger) and wait until they are gone.
pkill -x llama-server
pkill -x whisper-server
pkill -f 'clipseg_worker[.]py'
pkill -f 'whisper_cpp_adapter[.]py'
pkill -f 'eval_voice[.]py'
pkill -x tegrastats
for i in $(seq 30); do
  pgrep -x llama-server >/dev/null || pgrep -x whisper-server >/dev/null || \
    pgrep -f 'clipseg_worker[.]py' >/dev/null || break
  sleep 1
done
pkill -9 -x llama-server; pkill -9 -x whisper-server; pkill -9 -f 'clipseg_worker[.]py'
sleep 2
