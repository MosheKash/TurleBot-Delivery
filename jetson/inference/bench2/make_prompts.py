"""Test B prep (Jetson, host venv with torch, GPU): CLIPSeg text embeddings of the prompts.

  ../venv/bin/python make_prompts.py        -> prompts.npz (names, cond[P, 512])
The TensorRT engine takes the embedding as an input, so any prompt works with the same engine.
Runs the text model on the GPU: NVIDIA's torch 2.1 wheel gives NaN on the Jetson CPU.
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault('HF_HUB_OFFLINE', '1')
MODEL_ID = 'CIDAS/clipseg-rd64-refined'

PROMPTS = [
    'red, green, blue and purple boxes',      # the 11-16 style prompt with the new colors
    'a red, green, blue or purple object',
    'a colored triangular prism',
    'a small colored house',
    'a colored box',
    'a red object', 'a green object', 'a blue object', 'a purple object',
]


def main():
    import torch
    from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor
    proc = CLIPSegProcessor.from_pretrained(MODEL_ID)
    model = CLIPSegForImageSegmentation.from_pretrained(MODEL_ID).eval().cuda()
    conds = []
    for p in PROMPTS:
        tok = proc.tokenizer([p], return_tensors='pt')
        with torch.no_grad():
            c = model.get_conditional_embeddings(batch_size=1, input_ids=tok['input_ids'].cuda(),
                                                 attention_mask=tok['attention_mask'].cuda()).cpu()
        assert torch.isfinite(c).all(), p
        conds.append(c.numpy().astype(np.float32)[0])
        print(f'{p!r}: ok', flush=True)
    np.savez(os.path.join(HERE, 'prompts.npz'), names=np.array(PROMPTS), cond=np.stack(conds))
    print('wrote prompts.npz', np.stack(conds).shape)


if __name__ == '__main__':
    main()
