#!/bin/bash
cd /root/ros2_ws/replay
B="-p scan_buffer_size:=300 -p scan_buffer_maximum_scan_distance:=20.0"
M="-p correlation_search_space_smear_deviation:=0.03"
W="-p coarse_search_angle_offset:=0.12"
T="-p angle_variance_penalty:=0.1 -p minimum_angle_penalty:=0.3 -p distance_variance_penalty:=0.1 -p minimum_distance_penalty:=0.3"
run2(){ bash run_variant2.sh d2_$1 41 "" "$2" & bash run_variant2.sh d2_$3 42 "" "$4" & wait; }
run2 A1 "" buf "$B"
run2 smear "$M" every "-p minimum_travel_distance:=0.0 -p minimum_travel_heading:=0.0"
run2 bufsm "$B $M" trust "$T"
run2 all "$B $M $W $T" A2 ""
touch d2.done
