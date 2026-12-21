#!/bin/bash
# Run every benchmark configuration in a row (about 2-3 hours). Log: results/run_all.log
#   setsid nohup bash run_all.sh > results/run_all.log 2>&1 < /dev/null &
cd "$(dirname "$0")"
M=../llm/models
Q4=qwen3.5-4b-q4_k_m.gguf; Q3=qwen3.5-4b-q3_k_m.gguf; IQ4=qwen3.5-4b-iq4_xs.gguf
LFM=lfm3-1.7b-q4_k_m.gguf

# run NAME QWEN WHISPER CLIPSEG: default start order; if something does not fit, try again
# with CLIPSeg started first (NAME_alt) to see whether any order fits.
run() {
  bash run_config.sh "$1" "$2" "$3" "$4"
  if grep -q '"fail"' "results/$1/status.json"; then
    bash run_config.sh "$1_alt" "$2" "$3" "$4" c,w,l
  fi
}

echo "== start $(date)"
# 1. CLIPSeg backends alone: accuracy, latency, memory
for b in torch trt onnx; do bash run_config.sh cs_$b - - $b c none; done
# 2. the six configurations (Q3 ones first, so its file can be swapped for IQ4_XS)
run c2 $Q3 base.en torch
run c1 $Q4 base.en torch
run c6 $LFM base.en torch
run c3 $Q4 base.en trt
run c5 $Q4 base.en onnx
# 3. swap Q3_K_M for IQ4_XS (disk is nearly full), then the last configuration
rm -f $M/$Q3 clipseg_fp32.onnx
wget -q -c -O $M/$IQ4 https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-IQ4_XS.gguf
SIZE=$(stat -c %s $M/$IQ4)
echo "IQ4_XS size $SIZE (expected 2477053088)"
if [ "$SIZE" = "2477053088" ]; then
  run c4 $IQ4 base.en-q5_1 trt
else
  echo "IQ4_XS download incomplete; skipping c4"
fi
echo "== all done $(date)"
touch results/ALL_DONE
