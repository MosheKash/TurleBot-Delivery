# Results

Summaries only; raw rosbags, camera frames and `.npz` exports are in [`data/`](../data) (Git LFS).

| Folder | What |
|---|---|
| `maps/` | Two arena maps the robot built and froze by itself (2026-12-10), 1 cm (`.pgm` + `.yaml`, map_server format) |
| `slam/20261105_pi4_stationary` | SLAM throughput/latency/CPU on the Pi 4 at 5 and 2.5 cm ([docs/slam.md](../docs/slam.md)) |
| `slam/20261119_res` | Resolution and beam-count comparison (1, 1.5, 2.5 cm; 360 vs 1440 beams): maps, wall thickness, `compare.png` |
| `slam/20261201_drift`, `slam/20261203_drift` | Heading-drift study: maps, replay logs, figures |
| `slam/20261208_run*` | First full auto-mapping runs in a new room: frozen maps and bag metadata |
| `jetson/` | Model benchmarks on the Jetson: CLIPSeg, Whisper tiny/base/small/medium, Vosk (`.json`/`.txt` + `tegrastats` logs + CLIPSeg mask figures) |
| `llm/` | Local LLM command-parser evaluation (llama.cpp on the Jetson), with and without the rule paths |

Larger evaluation outputs (overnight voice tests, cloud LLM comparison, CLIPSeg on rendered frames)
are next to their harnesses in [`jetson/inference/bench2/results`](../jetson/inference/bench2/results)
and [`jetson/inference/bench/results`](../jetson/inference/bench/results).
