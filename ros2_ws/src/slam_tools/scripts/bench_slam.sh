#!/usr/bin/env bash
# SLAM throughput benchmark. Run INSIDE the ros2_humble container:
#   bash $(ros2 pkg prefix slam_tools)/share/slam_tools/scripts/bench_slam.sh [seconds]
# Robot stays still. Each config forces slam_toolbox to process EVERY scan
# (min travel/time = 0), which measures its max scan-matching rate on the Pi.
# Starts turtlebot3 bringup itself if /scan isn't already being published.
# (no set -u: ROS setup.bash references unset vars)
DUR=${1:-45}
OUT=/root/ros2_ws/bench_results/$(date +%Y%m%d_%H%M%S)
mkdir -p "$OUT"
PARAMS=$(ros2 pkg prefix slam_tools)/share/slam_tools/config/slam_pi.yaml
source /opt/ros/humble/setup.bash

BRINGUP_PID=
if ! pgrep -f turtlebot3_ros >/dev/null; then
  echo "[bench] starting turtlebot3 bringup"
  ros2 launch turtlebot3_bringup robot.launch.py > "$OUT/bringup.log" 2>&1 &
  BRINGUP_PID=$!
  sleep 12
fi
ros2 run slam_tools scan_normalizer > "$OUT/scan_normalizer.log" 2>&1 &
NORM_PID=$!
cleanup() {
  pkill -INT -f "[a]sync_slam_toolbox_node"; kill -INT $NORM_PID 2>/dev/null
  if [ -n "$BRINGUP_PID" ]; then
    kill -INT $BRINGUP_PID; sleep 5
    pkill -9 -f "[t]urtlebot3_ros|[l]d08_driver|[r]obot_state_publisher"   # launch can orphan these
  fi
}
trap cleanup EXIT

run() {  # label, extra -p overrides...
  local label=$1; shift
  echo; echo "[bench] ===== $label ====="
  pkill -INT -f "[a]sync_slam_toolbox_node"; sleep 2
  ros2 run slam_toolbox async_slam_toolbox_node --ros-args --params-file "$PARAMS" "$@" \
      > "$OUT/slam_$label.log" 2>&1 &
  sleep 8
  ros2 run slam_tools slam_bench --duration "$DUR" --label "$label" --json "$OUT/$label.json"
  pkill -INT -f "[a]sync_slam_toolbox_node"; sleep 3
}

EVERY=(-p minimum_travel_distance:=0.0 -p minimum_travel_heading:=0.0 -p minimum_time_interval:=0.0)
run every_scan_5cm   "${EVERY[@]}" -p resolution:=0.05  -p map_update_interval:=1.0
run every_scan_2.5cm "${EVERY[@]}" -p resolution:=0.025 -p map_update_interval:=1.0
run every_scan_fastmap "${EVERY[@]}" -p resolution:=0.05 -p map_update_interval:=0.1
run every_scan_noloop "${EVERY[@]}" -p resolution:=0.05 -p map_update_interval:=1.0 -p do_loop_closing:=false

python3 - "$OUT" <<'PY'
import json, glob, sys
rows = [json.load(open(f)) for f in sorted(glob.glob(sys.argv[1] + '/*.json'))]
keys = ['label','scan_hz','processed_hz','processed_frac_of_scans','scan_to_pose_ms_median',
        'scan_to_pose_ms_p95','map_period_s_mean','map_period_s_max','slam_cpu_pct','slam_rss_mb_last','load1']
print('\n' + ' | '.join(keys)); print('|'.join(['---']*len(keys)))
for r in rows: print(' | '.join(str(r.get(k)) for k in keys))
PY
echo "[bench] results in $OUT"
