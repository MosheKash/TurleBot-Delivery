#!/bin/bash
# Start the LLM server for the voice parser: bash run_server.sh [model.gguf]
# Serves an OpenAI-style API on http://127.0.0.1:8080
# Thinking is turned off (newer models like LFM3 / Qwen3.5 think by default): it is slow
# and clashes with the forced JSON schema. Older models ignore these flags.
# Default Qwen3.5-4B: best in the 2026-11-16 benchmark (56/58, about 2.2 s, about 3.4 GB).
# Memory settings (Jetson RAM is shared by CPU and GPU, and the GPU allocator does not reclaim
# the file cache): start whisper.cpp FIRST (../whisper_cpp/run_whisper_cpp.sh), then this.
#   --load-mode dio            read the model with direct I/O, so it does not fill the file cache
#   -ub 128                    smaller working buffers (the long system prompt is cached anyway)
#   GGML_CUDA_DISABLE_GRAPHS=1 CUDA graphs ran out of memory next to whisper.cpp
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL=${1:-qwen3.5-4b-q4_k_m.gguf}
GGML_CUDA_DISABLE_GRAPHS=${GGML_CUDA_DISABLE_GRAPHS:-1} exec ~/llama.cpp/build/bin/llama-server -m "$DIR/models/$MODEL" \
  -ngl 99 -c 2048 -ub 128 -np 1 --host 127.0.0.1 --port 8080 --load-mode dio \
  --jinja --reasoning off --chat-template-kwargs '{"enable_thinking":false}'
