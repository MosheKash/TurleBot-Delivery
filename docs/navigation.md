# Navigation and the delivery mission (`arena_nav`, `delivery_nav`)

## `arena_nav`: the driver

A pure-Python driver (numpy + stdlib, no ROS) with the interface `explore()`, `go_to_house(house)`,
`go_home()`, `cancel()`, `poll()`. `poll()` returns `idle` / `active` / `arrived` / `failed` /
`interrupted` (a person is driving). The owner feeds sensors in through `on_*` methods and calls
`step(now)` at 10 Hz. [`ros_adapter.make_driver()`](../ros2_ws/src/arena_nav/arena_nav/ros_adapter.py)
wires it to ROS. **It is off by default**: unless `enabled=True`, every goal fails at once and nothing
is ever sent to the motors.

| Module | Role |
|---|---|
| `planner.py` | Inflates the 1 cm map into 2 cm cells. One Dijkstra from the robot gives the cost to every cell, so choosing among many goals is cheap; `astar()` for single goals; path smoothing. Keeps the robot centre ≥ 12.5 cm from walls (the camera lens is ~12 cm ahead of the axle), prefers 20 cm. Unknown cells are blocked. A robot starting beside a wall may leave through cells closer than that, at high cost |
| `explore.py` | Frontier patches on the full-resolution grid (≥ 10 cells; the first sweep ignores patches under 25) and the viewpoint to look at each one from |
| `follow.py` | Path follower and safety guard in the robot frame: turn in place above 0.5 rad of heading error; stops for any lidar return in the swept width closer than 3.5 cm ahead of the lens; no turning with a point within the camera tip's radius; stops on stale scan/odom/TF or too few valid beams |
| `driver.py` | Goals, recovery (back up and replan after 1 s blocked, give up after 6 recoveries), seen-but-unmapped obstacles kept for 30 s, the house approach, manual-takeover detection |

Caps: 0.12 m/s and 0.8 rad/s. Exploration starts with one in-place turn and a 12 cm creep, because a
parked robot has only one sparse scan. It ends `arrived` when `map_supervisor` reports the map
frozen (cap: 420 s of exploring).

### Approaching a house

The semantic map gives each house as an axis-aligned box around a **triangular** prism, so stopping
at a fixed distance from the box leaves anything from 6 to 16 cm of real gap. The approach:

1. A* to 0.20 m (robot centre) from the house box, then turn to face it.
2. **Lidar creep:** drive straight while measuring the face with the returns in a ±4 cm corridor
   straight ahead, until the camera lens is `approach_gap` (5 cm) from the face. The creep is
   skipped if fewer than 4 returns hit the face, or the face is more than 15 cm from where the map
   predicts it (wrong face); a corner of the body may not come closer than the gap.
3. Dwell 3 s, report done, back up 10 cm before leaving.

Simulated over 482 house visits (`SIM_GAP=0.05 python sim.py 20`): **0 collisions, lens gap median
6.5 cm (p10–p90 5.3–12.6 cm)**, 448/482 houses reached, 165/180 returns home. Without the creep the
median gap was 16.5 cm. The goal was under 10 cm without touching.

### Simulator

[`arena_nav/test/sim.py`](../ros2_ws/src/arena_nav/test/sim.py) is a 2-D simulator built from two
real saved maps, with odometry drift, lidar noise, blocked paths, sensor dropouts, a new obstacle
and map resets. `SIM_VIEWCAP=0 python sim.py` over 10 seeds × 16 scenarios: 0 collisions and a freeze
after 132–188 s (median). About 1 run in 10 per scenario ends "nothing left to explore but map not
frozen" (5 in 10 with heavy drift).

## `delivery_nav`: the mission

`mission_node` is a thin ROS wrapper. [`runner.py`](../ros2_ws/src/delivery_nav/delivery_nav/runner.py)
holds the node logic and [`mission_core.py`](../ros2_ws/src/delivery_nav/delivery_nav/mission_core.py)
the state machine, both without ROS. With `driver: arena` the mission node also runs the
auto-mapping, so it replaces `explore_node`.

Flow: launch → `mapping` (waiting) → *Start* (`/arena/explore`) → explore → the map counts as ready
when the driver reports the freeze **and** a house list has arrived → `idle` → order →
`driving`/`delivering` per house → `going_home` → `idle`.

| Rule | Behaviour |
|---|---|
| Start gating | Nothing moves until `enabled:=true` **and** *Start*. Pressing Start again while mapping restarts exploration |
| Orders while mapping | Ignored (order_manager refuses them by voice) |
| Each house | A* + creep + dwell + "done"; unreachable → `failed: unreachable`, next house; color not on the map → `failed: no_such_house` |
| After the last house | Drive home automatically (done or failed) |
| Home | Where the robot was at *Start*. A map reset (N) clears it and the next Start sets it again |
| Stop / resume | `/mission/control stop` halts within one control period; manual driving counts as stop |
| Cancel | Stop in place, do not go home |
| Time limit | 300 s per order, pausing while stopped; then the rest fail `time_limit` and it goes home |
| Exploration failure | Stays in `mapping`; the reason is shown in the window (`explore_error` in `/arena/status`) until N or a new Start |

Config: [`config/delivery_nav.yaml`](../ros2_ws/src/delivery_nav/config/delivery_nav.yaml).
`driver: fake` and `houses_source: fake` run the whole mission without moving, for desk and
wheels-up tests. `test/test_voice_loop.py` connects the real `OrderManager` and the mission through
fake topics and checks every case above end to end.

## Known limits

- Home relies on the map frame ≈ the odometry frame (odometry-only SLAM); the localizer corrects a
  few cm after the freeze.
- The LDS-02 can miss dark or shiny faces at short range ("approach skipped: face not seen" in
  `mission.log`); an angled approach can stop at a corner 6–12 cm away; backing up is blind to the
  sides; a light cardboard house could be pushed (only a 1.5 s not-moving check).
- Exploration can occasionally finish with the map not frozen (see the simulator numbers).
