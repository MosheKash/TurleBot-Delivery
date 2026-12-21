#!/bin/bash
# Third batch: c3 and c6 again with the LLM warm-up, and LFM3 voice without CLIPSeg.
cd "$(dirname "$0")"
while [ ! -f results/AFTER_DONE ]; do sleep 30; done
echo "== batch 3 $(date)"
bash run_config.sh c3w qwen3.5-4b-q4_k_m.gguf base.en trt
grep -q "\"fail\"" results/c3w/status.json && bash run_config.sh c3w_alt qwen3.5-4b-q4_k_m.gguf base.en trt c,w,l
bash run_config.sh c6w lfm3-1.7b-q4_k_m.gguf base.en torch
bash run_config.sh lfm_voice lfm3-1.7b-q4_k_m.gguf base.en - w,l
echo "== batch 3 done $(date)"
touch results/AFTER2_DONE
