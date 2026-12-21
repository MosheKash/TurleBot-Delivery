#!/usr/bin/env bash
# Resolution / beam-binning benchmark. Run INSIDE the ros2_humble container,
# with the robot STATIONARY and nothing else running (stop_all.sh first):
#   bash $(ros2 pkg prefix slam_tools)/share/slam_tools/scripts/bench_res.sh [seconds]
# For each config it starts scan_normalizer + slam_toolbox processing EVERY scan
# (worst-case compute), measures with slam_bench, saves the map, and scores the
# maps' wall sharpness with map_quality.py (same scene, so they are comparable).
# (no set -u: ROS setup.bash references unset vars)
DUR=${1:-40}
OUT=/root/ros2_ws/bench_results/res_$(date +%Y%m%d_%H%M%S)
mkdir -p "$OUT"
SHARE=$(ros2 pkg prefix slam_tools)/share/slam_tools
PARAMS=$SHARE/config/slam_pi.yaml
source /opt/ros/humble/setup.bash

echo "[bench] starting turtlebot3 bringup"
ros2 launch turtlebot3_bringup robot.launch.py > "$OUT/bringup.log" 2>&1 &
BRINGUP_PID=$!
sleep 12
cleanup() {
  pkill -INT -f "[a]sync_slam_toolbox_node"; pkill -INT -f "[s]lam_tools/scan_normalizer"
  kill -INT $BRINGUP_PID; sleep 5
  pkill -9 -f "[t]urtlebot3_ros|[l]d08_driver|[r]obot_state_publisher|[a]sync_slam_toolbox_node|[s]can_normalizer"
}
trap cleanup EXIT

EVERY=(-p minimum_travel_distance:=0.0 -p minimum_travel_heading:=0.0 -p minimum_time_interval:=0.0
       -p map_update_interval:=1.0)

run() {  # label, beams, extra slam -p overrides...
  local label=$1 beams=$2; shift 2
  echo; echo "[bench] ===== $label (beams=$beams $*) ====="
  ros2 run slam_tools scan_normalizer --ros-args -p beams:=$beams > "$OUT/norm_$label.log" 2>&1 &
  ros2 run slam_toolbox async_slam_toolbox_node --ros-args --params-file "$PARAMS" \
      "${EVERY[@]}" "$@" > "$OUT/slam_$label.log" 2>&1 &
  sleep 8
  ros2 run slam_tools slam_bench --duration "$DUR" --label "$label" --json "$OUT/$label.json"
  ros2 run nav2_map_server map_saver_cli -f "$OUT/$label" \
      --ros-args -p map_subscribe_transient_local:=true > /dev/null 2>&1
  pkill -INT -f "[a]sync_slam_toolbox_node"; pkill -INT -f "[s]lam_tools/scan_normalizer"; sleep 3
  pkill -9 -f "[a]sync_slam_toolbox_node|[s]can_normalizer"; sleep 1
}

run b360_r2.5    360 -p resolution:=0.025
run b1440_r2.5  1440 -p resolution:=0.025
run b1440_r1.5  1440 -p resolution:=0.015
run b1440_r1.0  1440 -p resolution:=0.01
# (correlation_search_space_resolution 0.005 aborts: "Smear deviation too small", so 1 cm is the floor)

python3 - "$OUT" <<'PY'
import json, glob, sys
rows = [json.load(open(f)) for f in sorted(glob.glob(sys.argv[1] + '/*.json'))]
keys = ['label','scan_hz','processed_hz','processed_frac_of_scans','scan_to_pose_ms_median',
        'scan_to_pose_ms_p95','map_period_s_mean','map_period_s_max','slam_cpu_pct','slam_rss_mb_last']
print('\n' + ' | '.join(keys)); print('|'.join(['---']*len(keys)))
for r in rows: print(' | '.join(str(r.get(k)) for k in keys))
PY
echo; python3 "$SHARE/scripts/map_quality.py" "$OUT"/*.yaml
echo "[bench] results in $OUT"
