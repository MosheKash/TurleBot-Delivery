#!/bin/bash
# Build whisper.cpp's whisper-server with CUDA for the Xavier NX (sm_72) and get base.en.
# Why: the PyTorch Whisper server needs about 1.9 GB (mostly the CUDA runtime), which leaves
# no room for Qwen3.5-4B. whisper.cpp uses the same ggml library as llama.cpp, no PyTorch.
# Run: bash setup_whisper_cpp.sh   (log: setup.log next to it)
set -e
export PATH=$HOME/.local/bin:/usr/local/cuda/bin:$PATH
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG=$DIR/setup.log
exec > >(tee "$LOG") 2>&1

if [ ! -x ~/whisper.cpp/build/bin/whisper-server ]; then
  [ -d ~/whisper.cpp ] || git clone --depth 1 https://github.com/ggml-org/whisper.cpp ~/whisper.cpp
  cd ~/whisper.cpp
  cmake -B build -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=72 \
        -DWHISPER_BUILD_TESTS=OFF -DCMAKE_BUILD_TYPE=Release
  cmake --build build --target whisper-server -j 5
fi
~/whisper.cpp/build/bin/whisper-server --help | head -3

mkdir -p "$DIR/models" && cd "$DIR/models"
[ -s ggml-base.en.bin ] || wget -q -O ggml-base.en.bin \
  https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin
ls -l
echo SETUP_DONE
