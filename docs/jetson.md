# Jetson Xavier NX: inference and benchmarks

The Pi 4 is too weak for neural networks, so model inference runs on a Jetson Xavier NX (6 Carmel
cores, 384-core Volta GPU, **about 6.7 GB of RAM shared between CPU and GPU**, JetPack 5.1 / L4T
R35.6, CUDA 11.4). In the final system it runs whisper.cpp and the voice node; the cloud LLM is
called from there too.

## Benchmarks

Measured in `MODE_20W_6CORE` with `jetson_clocks`, each model in a fresh process with `tegrastats`
logging ([`jetson/inference/run_benchmarks.sh`](../jetson/inference/run_benchmarks.sh), raw output
in [`results/jetson/`](../results/jetson)).

| Model | Setting | Latency | Notes |
|---|---|---|---|
| CLIPSeg `rd64-refined` | fp16, 1 prompt | 85 ms full pipeline (~12 FPS) | fp32: 195 ms. 4 prompts fp16: 239 ms. Load ~28 s |
| Whisper tiny.en (PyTorch) | fp16, 11 s / 3 s clip | 724 / 336 ms | 144 MiB GPU. Least accurate |
| Whisper base.en (PyTorch) | fp16, 11 s / 3 s | 1073 / 436 ms | 229 MiB. Best trade-off |
| Whisper small.en (PyTorch) | fp16, 11 s / 3 s | 1761 / 864 ms | 610 MiB |
| Whisper medium.en | fp16 | out of memory | Does not fit in the NX's shared memory |
| Vosk small-en-us-0.15 | CPU, streaming | ~46 ms per 200 ms chunk; final 23 ms after the audio ends | True streaming |
| Vosk en-us-0.22-lgraph | CPU | real-time factor 1.7 | Too slow |

<p align="center"><img src="images/clipseg_overlay.jpg" width="480" alt="CLIPSeg masks on a test image"></p>

Local LLMs through llama.cpp are compared in [voice.md](voice.md#evaluation).

## Writing inference code for the NX

- **Memory is the limit.** CUDA allocations fail once the page cache fragments memory
  (`NvMapMemAllocInternalTagged ... error 12`). Use fp16. Load Whisper on the CPU, cast it to half
  there (keeping LayerNorm in fp32), then move it to CUDA (`load_model()` in `bench_whisper.py`).
- Load models once at startup; loading takes 17–80 s.
- Call CLIPSeg with `interpolate_pos_encoding=True` for non-352 px images, then upsample its
  low-resolution logits and apply a sigmoid to get a full-resolution mask.
- Whisper pads every input to a 30 s window, so even short clips cost a full encoder pass.
  whisper.cpp avoids PyTorch's ~1.9 GB CUDA runtime footprint.
- `sudo nvpmodel -m 8 && sudo jetson_clocks` for stable maximum performance (not persistent across
  reboots). `tegrastats` needs root for power readings.
- Never `pip install torch` from PyPI on the Jetson: use NVIDIA's JetPack wheel ([setup.md](setup.md)).
- `osrf/ros:humble-desktop` is amd64 only; build from `ros:humble-ros-base` ([`jetson/docker/Dockerfile`](../jetson/docker/Dockerfile)).

## Folder map (`jetson/inference/`, deployed to `~/ENEE408I/` on the Jetson)

| Path | What |
|---|---|
| `start_voice.sh` | Starts whisper.cpp (if needed) and `voice_command_node` in the ROS container; `stop` stops both |
| `whisper_cpp/` | Build script, start script, and the HTTP adapter the voice node calls (port 8090 → whisper-server 8091) |
| `llm/` | llama.cpp build + model download, server start, the local-LLM parser benchmark, and an older PyTorch Whisper HTTP server |
| `bench_*.py`, `run_benchmarks.sh`, `make_clipseg_figure.py`, `assets/` | The model benchmarks above |
| `bench/`, `bench2/` | Larger evaluation harnesses: memory and co-location of Whisper + CLIPSeg + LLM, overnight voice tests with synthesized and noisy speech, cloud LLM failover, CLIPSeg/HSV house detection on rendered arena frames. Inputs and raw outputs are in [`data/jetson/`](../data); summaries are in `results/`. `bench2` names its tests by letter: A renders the frames, B CLIPSeg, C HSV tuning, D camera + lidar fusion, E endurance, F voice |
| `setup_vosk.sh` | Installs Vosk and its models |

The `voice_command` copies inside `llm/`, `bench/` and `bench2/` are frozen snapshots that those
evaluations import. The live package is `ros2_ws/src/voice_command`.
