# Raw data

Recordings and benchmark inputs, about 660 MB, stored with [Git LFS](https://git-lfs.com).
Run `git lfs install` before cloning. To clone the code only:
`GIT_LFS_SKIP_SMUDGE=1 git clone <url>`, then fetch parts with e.g. `git lfs pull --include "data/bags/**"`.

| Folder | What |
|---|---|
| `bags/` | Rosbag of the 2026-12-10 run (scan, odometry, IMU, camera, voice commands, orders, mission state; 208 MB) and its log |
| `slam/20261208_run*/` | Rosbags of the three 2026-12-08 auto-mapping runs, with their frozen maps and `.npz` exports |
| `slam/20261201_drift/`, `slam/20261203_drift/` | Heading-drift study: drives (`driveN.npz`), camera frames (`camN.npz`), topic exports (`jN.json`), offline SLAM replays (`.npy`, `.log`) |
| `slam/20261105_pi4_stationary/`, `slam/20261119_res/` | SLAM throughput and resolution benchmarks |
| `slam/pi_raw/` | The same two benchmarks as written on the Pi, with node logs |
| `maps/` | Every map saved on the Pi during the semester |
| `jetson/bench/`, `jetson/bench2/` | Benchmark inputs (`data/`: synthesized voice commands, rendered arena frames and labels) and raw outputs (CLIPSeg masks, server and tegrastats logs) |
| `jetson/llm/` | llama.cpp server logs and the first version (`v1`) of the local LLM evaluation |

Summaries and figures are in [`results/`](../results). Result files already in
[`jetson/inference/bench*/results`](../jetson/inference) or `results/llm` are not repeated here.

To rerun a Jetson benchmark, copy its inputs next to the harness, e.g.
`cp -r data/jetson/bench2/{data,prompts.npz} jetson/inference/bench2/`. The `analysis/` scripts
read `data/slam/` directly; run them from the repo root.
