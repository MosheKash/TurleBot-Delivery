#!/bin/bash
# Run F now; then B and E once F is over and the frames have arrived (data/frames/READY).
B2="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash $B2/run_night.sh "F"
for i in $(seq 720); do [ -f $B2/data/frames/READY ] && break; sleep 10; done
echo "[$(date '+%m-%d %H:%M:%S')] chain: frames ready=$( [ -f $B2/data/frames/READY ] && echo yes || echo no)" >> $B2/results/night.log
bash $B2/run_night.sh "B E"
