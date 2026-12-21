#!/usr/bin/env bash
# run_variant.sh NAME DOMAIN "normalizer ros-args" "slam ros-args"
# Replays the last SLAM segment of bags/drive_20261203_201517 through scan_normalizer + a fresh
# slam_toolbox on its own ROS_DOMAIN_ID, logging map->odom to replay/NAME.npy.

NAME=$1; export ROS_DOMAIN_ID=$2; NORM=$3; SLAMP=$4
source /opt/ros/humble/setup.bash; source /root/ros2_ws/install/setup.bash
OUT=/root/ros2_ws/replay; mkdir -p $OUT; L=$OUT/$NAME.log; : > $L
CFG=/root/ros2_ws/install/slam_tools/share/slam_tools/config/slam_pi.yaml
python3 /root/ros2_ws/replay/odom_tf.py $OUT/$NAME.npy >> $L 2>&1 & H=$!
/root/ros2_ws/install/slam_tools/lib/slam_tools/scan_normalizer --ros-args -p use_sim_time:=true -p beams:=1440 $NORM >> $L 2>&1 & N=$!
/opt/ros/humble/lib/slam_toolbox/async_slam_toolbox_node --ros-args -r __node:=slam_toolbox --params-file $CFG -p use_sim_time:=true $SLAMP >> $L 2>&1 & T=$!
sleep 6
ros2 bag play /root/ros2_ws/bags/drive_20261203_201517 --topics /scan /odom --clock 100 --start-offset 40 --disable-keyboard-controls >> $L 2>&1
sleep 3
kill -INT $H; sleep 2; kill -9 $N $T 2>/dev/null; wait $H 2>/dev/null
echo "$NAME done" >> $L
