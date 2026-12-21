#!/bin/bash
cd /root/ros2_ws/replay
for i in 1 2 3; do
 LX=-0.020 LY=0.0 bash run_variant_off.sh 1203_F_$i 41 "-p lidar_x:=-0.020" "" &
 LX=-0.020 LY=-0.010 bash run_variant_off.sh 1203_G_$i 42 "-p lidar_x:=-0.020" "" &
 wait
done
touch 1203_batch2.done
