# Perception: house detection and the semantic map (`house_vision`, `semantic_map`)

The camera only **names** things; the lidar map supplies their **shape**. Houses are found by
color in the camera image, and the detections vote on the lidar map's occupied cells, so a house
ends up as a colored object with an exact outline in map coordinates.

`ros2 launch semantic_map semantic_all.launch.py` starts `camera_node`, `house_detector_node` and
`semantic_mapper` with the tuned config
[`semantic_map/config/house_vision_tuned.yaml`](../ros2_ws/src/semantic_map/config/house_vision_tuned.yaml).
`house_vision`'s own `config/house_vision.yaml` keeps the older defaults; the integrated run reads only the
tuned file.

## Camera (`house_vision/camera_node`)

USB camera at the front of the robot, about 12 cm ahead of the axle, processed at 5 Hz. Color
stability mattered more than anything else:

- **White balance locked at 2800 K.** Auto white balance shifted the hues between frames.
- **Fixed exposure and gain** after an initial auto-exposure lock. With the defaults (gain 33) the
  houses were nearly black (V 10–20) and missed.
- Rooms differ: a gain tuned for one room overexposed a brighter one (cardboard V 222 instead of
  ~105) and nothing was labeled. [`cam_level.py`](../ros2_ws/src/slam_tools/scripts/automap/cam_level.py),
  run by `auto_start.sh` 35 s after start, steps exposure in multiples of 1/120 s (shorter exposures
  show 60 Hz flicker bands) and tunes gain until the cardboard border's median V is about 105.

## Detector (`house_vision/hsv_detector.py`)

Per color: HSV threshold → morphological clean-up → contours → boxes, then shape filters drop
blobs that do not look like a box standing on the floor (too small, hollow, too thin, above the
horizon). No ROS, so it is unit tested (`test/test_hsv_detector.py`) and runs offline on recorded
frames (`house_vision/tools/run_offline.py`).

Lessons from tuning on real frames:
- Red and purple share hues around 170–5 on this camera; **saturation** separates them.
- The blue house is very dark, and saturation (68–111) separates it from the dark side of green
  (148–196); hue does not.
- Cardboard walls under warm light fall inside red's hue and saturation range, so `v_max` separates
  them.
- The first ranges were tuned on 2383 rendered arena frames
  ([`jetson/inference/bench2/hsv_tune.py`](../jetson/inference/bench2/hsv_tune.py): 1937/2336 houses
  found, 3 wrong colors, 8 false). They were then retuned on recordings from the robot.

We also evaluated **CLIPSeg** (text-prompted segmentation) on the Jetson: 85 ms per frame in fp16
([jetson.md](jetson.md)), and camera–lidar fusion in `house_vision/fusion.py`. The final system
runs only the HSV detector, on the Pi.

## Semantic mapper (`semantic_map`)

[`core.py`](../ros2_ws/src/semantic_map/semantic_map/core.py) (numpy + OpenCV, no ROS): for each camera
frame, lidar points from `/scan_fixed` are projected into image columns with a pinhole model and vote
for the color of the box they fall in, or for "not a house". Votes accumulate in map-fixed cells, and
`classify()` labels the occupied cells of `/map`:

- Interior (non-border) objects are colored by camera votes alone. The rule: **nothing colored in
  the arena is not a house**. A closed lidar outline is filled by majority.
- `drop_nested`: a box at least 70% inside a bigger box of another color is dropped (purple patches
  on red, blue on shaded green).
- "Not a house" votes count at 0.4.
- A map reset (`/slam/map_reset`) clears all votes.

Outputs: `/semantic_map` (OccupancyGrid of labels), `/semantic_map/houses` (JSON list of
`{color, x, y, w, h}`, biggest first; the mission reads this), and a TCP feed for
`operator/semantic_viewer.py`.

**Camera calibration.** The camera pose was never measured by hand. It was fitted on a recorded
drive by replaying it through the mapper ([`analysis/automap/`](../analysis/automap)): **hfov 48°,
yaw 6° left, x 0.12 m, y 0**. The initial guesses (hfov 50°, yaw 0, y −0.04) let house points fall
outside their boxes, and red was mapped as an obstacle. With the fit, 93–99% of house votes are
right and all four houses are labeled in the replays. The optimum is broad: yaw 4–8° and hfov
42–52° all work.

In replays of recorded runs with the final rules, green was labeled about 8 s after Start, and red and blue about 29 s.
