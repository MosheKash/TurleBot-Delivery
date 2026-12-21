# Analysis scripts

One-off research scripts from the semester, kept for reference. **They are not maintained**: many
have hard-coded data paths. Run them from the repo root: they read the recordings in
[`data/`](../data) (Git LFS) and import the packages in `ros2_ws/src`. The `.sh` and rclpy scripts ran in
the robot's ROS container (`/root/ros2_ws`); the bags `drive1` and `drive_20261203_201517` they replay were not kept. They need numpy and scipy, sometimes OpenCV.

| Folder | What it was used for |
|---|---|
| `drift/` | Finding the heading-drift and doubled-wall causes: spin-in-place recording and analysis (`spin_rec.py`, `analyze_spin3.py`), bag → npz export (`bag2npz*.py`, `20261203/db3_local.py` works without ROS), offline slam_toolbox replays of a recorded drive with variant settings (`run_variant.sh`, `odom_tf.py`, `show.py`), map rebuilding and scoring (`rebuild.py`, `wallsvsobj3.py`, `slices.py`), scan-to-growing-map ground truth (`20261203/gt_grow*.py`). Findings: [docs/slam.md](../docs/slam.md) |
| `automap/` | Auto-mapping runs: run timelines (`an6.py`), detector tuning on recorded frames (`tune*.py`, `sweep.py` for camera settings), semantic label replays from a bag (`bag_sem.py`, `replay_sem.py`, `sem_replay/`, which also fitted the camera pose), planner tests on saved maps (`replan.py`, `live_test*.py`), the frontier give-up rule replay (`gu.py`). Findings: [docs/perception.md](../docs/perception.md), [docs/navigation.md](../docs/navigation.md) |

Small recorded drives used by the automated tests are in
[`ros2_ws/src/slam_tools/test/data`](../ros2_ws/src/slam_tools/test/data).
