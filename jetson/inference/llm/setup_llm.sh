#!/bin/bash
# Build llama.cpp with CUDA for the Xavier NX (sm_72) and download the candidate models.
# Run once: bash setup_llm.sh   (takes 30-60 min, mostly the CUDA build)
set -e
export PATH=$HOME/.local/bin:/usr/local/cuda/bin:$PATH
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG=$DIR/setup.log
exec > >(tee "$LOG") 2>&1

if [ ! -x ~/llama.cpp/build/bin/llama-server ]; then
  which nvcc > /dev/null || { echo "nvcc missing: sudo apt install cuda-nvcc-11-4 cuda-cudart-dev-11-4 libcublas-dev-11-4 cuda-driver-dev-11-4"; exit 1; }
  rm -rf ~/llama.cpp/build
  [ -d ~/llama.cpp ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp ~/llama.cpp
  cd ~/llama.cpp
  cmake -B build -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=72 -DLLAMA_CURL=OFF \
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DCMAKE_BUILD_TYPE=Release
  cmake --build build --target llama-server -j 5
fi
~/llama.cpp/build/bin/llama-server --version

mkdir -p "$DIR/models" && cd "$DIR/models"
get() { [ -s "$2" ] || wget -q --show-progress -O "$2" "$1"; }
get https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf qwen2.5-1.5b-instruct-q4_k_m.gguf
get https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf qwen2.5-3b-instruct-q4_k_m.gguf
get https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf llama-3.2-3b-instruct-q4_k_m.gguf
ls -lh
echo SETUP_DONE
