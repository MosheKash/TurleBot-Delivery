#!/bin/bash
cd /root/ros2_ws/replay
for i in 1 2 3; do
 bash run_variant.sh 1203_A_$i 41 "" "" & 
 bash run_variant.sh 1203_E_$i 42 "" "-p do_loop_closing:=false" &
 wait
done
touch 1203_batch.done
