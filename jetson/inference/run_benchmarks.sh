#!/bin/bash
# Put the Xavier NX at max performance, then run both benchmarks while
# logging tegrastats (power, clocks, temps) alongside. tegrastats runs as
# root because the INA3221 power monitor is not readable by normal users.
set -e
cd "$(dirname "$0")"
mkdir -p results
# Uses sudo -A when SUDO_ASKPASS is set (for running over non-interactive ssh).
SUDO="sudo${SUDO_ASKPASS:+ -A}"

# MODE_20W_6CORE (ID 8): 20 W budget, all 6 CPU cores, GPU capped at 1109 MHz
# (the GPU's maximum). jetson_clocks then pins CPU/GPU/EMC at their max
# frequencies and the fan at full speed, so DVFS doesn't skew the timings.
$SUDO nvpmodel -m 8
$SUDO jetson_clocks
$SUDO jetson_clocks --fan
$SUDO nvpmodel -q | head -2 | tee results/power_mode.txt
$SUDO jetson_clocks --show >> results/power_mode.txt

source venv/bin/activate

# The NX's CPU and GPU share 8 GB of RAM, and CUDA allocations fail once the
# page cache has fragmented it. Each model therefore runs in a fresh process
# after the cache is dropped.
drop_caches() { sync; $SUDO sh -c 'echo 3 > /proc/sys/vm/drop_caches'; }

MODELS="${MODELS:-tiny.en base.en small.en medium.en}"
for m in $MODELS; do
  drop_caches
  $SUDO tegrastats --interval 500 --logfile "results/tegrastats_whisper_$m.log" &
  python bench_whisper.py --models "$m" --out "results/whisper_$m.json" 2>&1 \
    | tee "results/whisper_$m.txt"
  $SUDO tegrastats --stop
done

drop_caches
$SUDO tegrastats --interval 500 --logfile results/tegrastats_clipseg.log &
python bench_clipseg.py 2>&1 | tee results/clipseg.txt
$SUDO tegrastats --stop

# Vosk is CPU-only (Kaldi); see setup_vosk.sh for the models.
drop_caches
$SUDO tegrastats --interval 500 --logfile results/tegrastats_vosk.log &
python bench_vosk.py 2>&1 | tee results/vosk.txt
$SUDO tegrastats --stop
