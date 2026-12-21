#!/bin/bash
# Extra: the smallest Qwen + smallest Whisper + TensorRT CLIPSeg (not in the original six).
cd "$(dirname "$0")"
while [ ! -f results/AFTER2_DONE ]; do sleep 30; done
echo "== extra $(date)"
bash run_config.sh c7 qwen3.5-4b-q3_k_m.gguf base.en-q5_1 trt
grep -q "\"fail\"" results/c7/status.json && bash run_config.sh c7_alt qwen3.5-4b-q3_k_m.gguf base.en-q5_1 trt c,w,l
echo "== extra done $(date)"
touch results/AFTER3_DONE
