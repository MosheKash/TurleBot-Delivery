#!/bin/bash
# After run_all.sh: redo c2 (its first voice test hit the empty-clip bug, fixed since).
# Q3_K_M was deleted to make room for IQ4_XS, so swap them back first.
cd "$(dirname "$0")"
M=../llm/models
while [ ! -f results/ALL_DONE ]; do sleep 30; done
echo "== c2 rerun $(date)"
rm -f $M/qwen3.5-4b-iq4_xs.gguf
wget -q -c -O $M/qwen3.5-4b-q3_k_m.gguf https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q3_K_M.gguf
SIZE=$(stat -c %s $M/qwen3.5-4b-q3_k_m.gguf); echo "Q3 size $SIZE (expected 2293388448)"
[ "$SIZE" = "2293388448" ] && bash run_config.sh c2 qwen3.5-4b-q3_k_m.gguf base.en torch
echo "== after done $(date)"
touch results/AFTER_DONE
