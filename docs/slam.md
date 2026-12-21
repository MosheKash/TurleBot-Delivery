# SLAM, auto-mapping and localization (`slam_tools`)

`ros2 launch slam_tools slam.launch.py auto:=true` starts the TurtleBot3 bringup, `scan_normalizer`,
slam_toolbox (`async_slam_toolbox_node`, config [`slam_pi.yaml`](../ros2_ws/src/slam_tools/config/slam_pi.yaml)),
`scan_localizer` and `map_supervisor`. Use this launch file rather than slam_toolbox's own
`online_async_launch.py`, which defaults to `use_sim_time:=true`.

## The LDS-02 needs a normalizer

`ld08_driver` publishes a different number of beams each revolution (about 244–251), with a
jittering `angle_min` and `range_max: 100`. slam_toolbox's Karto backend locks to the first scan's
size and rejects every later scan ("LaserRangeScan contains 248 range readings, expected 249"), so
no map is ever built. `scan_normalizer` bins `/scan` into a fixed grid on `/scan_fixed`:
**1440 bins of 0.25°** (an earlier 360 × 1° grid shifted points sideways by up to ±1.7 cm at
2 m, coarser than the map). Empty bins are `inf`. Raw `/scan` points 0° backwards; everything
downstream uses `/scan_fixed`.

## Motion deskew

`ld08_driver` stamps each scan at the **end** of the revolution, but the beams span the previous
`scan_time` (≈0.11 s). Nothing compensated for robot motion, so while turning every scan was rotated
by about 2.8° per rad/s, in opposite directions for left and right turns, which doubled the walls.
A spin-in-place recording measured fast left turns at −3.5° and fast right turns at +3.0°.

The LDS-02 measures the **last array index first** (beam *i* is at `stamp − i/(n−1)·scan_time`).
`scan_normalizer` moves each beam into the sensor frame at the stamp using interpolated `/odom`
(parameters `deskew`, `reverse_order`, `lidar_x = −0.032`, `odom_topic`). After the fix, left and
right turns agree within about 0.5°.

## Resolution and speed

Benchmarked with the robot stationary and every scan processed
([`results/slam/20261119_res`](../results/slam/20261119_res), [`20261105_pi4_stationary`](../results/slam/20261105_pi4_stationary)):

| Config | Scans processed | Scan→pose (median / p95) | `/map` period | SLAM CPU |
|---|---|---|---|---|
| 5 cm, 360 beams | 9.0 Hz (100%) | 61 / 82 ms | 1.0 s | 66% of a core |
| 2.5 cm, 360 beams | 9.2 Hz (100%) | 58 / 80 ms | 1.0 s | 65% |
| 5 cm, map every 0.1 s | 9.3 Hz (100%) | 61 / 92 ms | 0.10 s | 92% |
| **1 cm, 1440 beams** | 100% | 75 ms median | 0.3 s | ≈104% |

With 1 cm cells and 0.25° beams, walls are 1.7 cm thick (3.5 cm at 2.5 cm / 1° beams). 1 cm is
the floor: `correlation_search_space_resolution: 0.005` aborts ("Smear deviation too small"). The
Pi 4 keeps up with the ≈9 Hz lidar; the sensor is the limit, not the CPU. Final settings: 1 cm
cells, `/map` every 0.3 s, a new scan every 5 cm or 0.1 rad, 8 m max range.

## Odometry-only mapping (why scan matching is off)

Heading drift produced doubled walls, copies rotated a few degrees apart. Offline replays of
recorded drives ([`analysis/drift/`](../analysis/drift), [`results/slam/20261201_drift`](../results/slam/20261201_drift),
[`20261203_drift`](../results/slam/20261203_drift)) showed:

- Wheel odometry yaw (from the OpenCR gyro) is good: 0.1° error after 943° of spinning in place,
  2–4° of drift per lap of the arena.
- **slam_toolbox made it worse.** In a 2 m arena loop closure never fired, and scan-to-recent-scans
  chaining added a bias: the SLAM map ended rotated −8.7° where odometry alone gave −5.4°. Over a
  full drive, SLAM's return-to-start heading error was 9–12° against 2–3.5° for odometry only.
- Variants tried (deskew off, beam order reversed, penalty tuning, no loop closure) ranged from
  −6.4° to −11.4°; none beat odometry.

So `slam_pi.yaml` has `use_scan_matching: false` and `do_loop_closing: false`. slam_toolbox only
builds the grid from odometry poses, and `scan_localizer` owns `map→odom`.

## Completeness and freeze (`map_supervisor`)

`map_complete.assess()` finds the arena square (rotated, with drift-thickened walls) and checks:
all four sides seen (90% coverage, no gap over 15 cm) and no reachable unexplored frontier patch of
20 cells or more, for 3 s. Then the supervisor asks the explorer to stand still, pauses
slam_toolbox (`/slam_toolbox/pause_new_measurements`), verifies the map stopped changing, saves it
to `~/ros2_ws/maps/auto_<time>` and publishes `/slam/frozen = true`. Frontiers that do not shrink
for 45 s, or anything left after 150 s with the walls closed, are given up. Timeout: 1200 s.

## Localization after the freeze (`scan_localizer`)

Matches each deskewed scan to the frozen map with a distance field (numpy only), starting from the
last pose plus the odometry delta. It rejects bad matches (inlier fraction, residual, jump limits),
coasts on odometry, and recovers with a wide search after a sustained loss, refusing ambiguous answers
(a near-square arena has 90° aliases). Offline, matching scans to a growing map kept 98–100% of
points within 3 cm on both recorded drives. Tests: `test/test_scan_localizer.py` on the recorded
drives in `test/data/`.

## Operator link (`wasd_bridge`)

TCP port 8765, newline-delimited JSON. At 10 Hz it sends pose, battery, topic rates and mission
status, and on every `/map` update the full-resolution map (one byte per cell, zlib + base64). The
client sends `{lin, ang}` at 20 Hz; the bridge stops the robot 0.3 s after commands stop. It also
publishes the `/drive/manual` heartbeat, `/arena/explore` (Start), and `/slam/map_reset` (N). It
resets the map by restarting slam_toolbox, because 2.6.10 has no reset service. Its Record button
runs `ros2 bag` into `~/ros2_ws/bags/`.
