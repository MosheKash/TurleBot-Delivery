"""One-time CLIPSeg preparation on the Jetson (runs in the host venv: torch + transformers).

  python clipseg_prep.py pilot  --images data/images        # compare prompts (PyTorch fp16)
  python clipseg_prep.py tokens --prompt "a colored box"     # write tokens.npz
  python clipseg_prep.py export                              # clipseg_fp32.onnx (fixed shapes)
  python clipseg_prep.py quant                               # clipseg_int8.onnx (dynamic int8)

TensorRT engine (opset 16: TensorRT 8.5 cannot parse the opset-17 LayerNormalization op):
  trtexec --onnx=clipseg_fp32.onnx --fp16 --saveEngine=clipseg_fp16.engine
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_ID = 'CIDAS/clipseg-rd64-refined'
os.environ.setdefault('HF_HUB_OFFLINE', '1')


def fix_pos(model, size=352):
    """Bake the 224 -> 352 position-embedding interpolation into the weights (the same math
    as interpolate_pos_encoding=True), so exported graphs have no bicubic resize in them."""
    import torch
    emb = model.clip.vision_model.embeddings
    n = (size // emb.patch_size) ** 2 + 1
    with torch.no_grad():
        pos = emb.interpolate_pos_encoding(torch.zeros(1, n, emb.embed_dim), size, size)[0]
        new = torch.nn.Embedding(n, emb.embed_dim)
        new.weight.copy_(pos)
    emb.position_embedding = new
    emb.num_patches, emb.num_positions, emb.image_size = n - 1, n, size
    emb.register_buffer('position_ids', torch.arange(n)[None], persistent=False)
    return model


def load_torch(dtype='fp16'):
    import torch
    from transformers import CLIPSegForImageSegmentation
    model = fix_pos(CLIPSegForImageSegmentation.from_pretrained(MODEL_ID).eval())
    if dtype == 'fp16':
        model = model.half().cuda()
    return torch, model


def pilot(images_dir):
    """Mean IoU of the thresholded mask vs the ground-truth house mask, per prompt."""
    from PIL import Image
    from transformers import CLIPSegProcessor
    sys.path.insert(0, HERE)
    from clipseg_common import preprocess, sigmoid
    torch, model = load_torch()
    proc = CLIPSegProcessor.from_pretrained(MODEL_ID)
    meta = json.load(open(os.path.join(images_dir, 'scenes.json')))[:36]
    prompts = sys.argv[2].split('|') if len(sys.argv) > 2 else [
        'a colored box', 'a box', 'a small house', 'a cardboard box',
        'a red, green, blue or yellow box', 'a toy house']
    out = {}
    for p in prompts:
        tok = proc.tokenizer([p], return_tensors='pt')
        ious = []
        for m in meta:
            x = torch.from_numpy(preprocess(os.path.join(images_dir, m['image']))).half().cuda()
            with torch.no_grad():
                lg = model(input_ids=tok['input_ids'].cuda(), pixel_values=x,
                           attention_mask=tok['attention_mask'].cuda()).logits.float().cpu().numpy()
            prob = np.asarray(Image.fromarray((sigmoid(lg.reshape(352, 352)) * 255).astype(np.uint8))
                              .resize((640, 480), Image.BILINEAR)) / 255.0
            lab = np.asarray(Image.open(os.path.join(images_dir, m['image'][:-4] + '_label.png')))
            gt = np.isin(lab, [o['id'] for o in m['objects'] if o['kind'] == 'house'])
            pred = prob > 0.4
            if gt.sum() == 0 and pred.sum() == 0:
                continue
            ious.append((gt & pred).sum() / max(1, (gt | pred).sum()))
        out[p] = float(np.mean(ious))
        print(f'{p!r:40s} mean IoU {out[p]:.3f}', flush=True)
    json.dump(out, open(os.path.join(HERE, 'results', 'prompt_pilot.json'), 'a'), indent=1)


def tokens(prompt):
    from transformers import CLIPSegProcessor
    import torch
    from transformers import CLIPSegForImageSegmentation
    tok = CLIPSegProcessor.from_pretrained(MODEL_ID).tokenizer([prompt], return_tensors='pt')
    # on the GPU: NVIDIA's torch 2.1 wheel gives NaN on the Jetson CPU (Conv2d, text model)
    model = CLIPSegForImageSegmentation.from_pretrained(MODEL_ID).eval().cuda()
    with torch.no_grad():   # the prompt is fixed, so its text embedding is a constant
        cond = model.get_conditional_embeddings(batch_size=1, input_ids=tok['input_ids'].cuda(),
                                                attention_mask=tok['attention_mask'].cuda()).cpu()
    assert torch.isfinite(cond).all()
    np.savez(os.path.join(HERE, 'tokens.npz'), input_ids=tok['input_ids'].numpy(),
             attention_mask=tok['attention_mask'].numpy(), cond=cond.numpy().astype(np.float32),
             prompt=prompt)
    print(prompt, tok['input_ids'], cond.shape)


def export():
    import torch
    from transformers import CLIPSegForImageSegmentation
    model = fix_pos(CLIPSegForImageSegmentation.from_pretrained(MODEL_ID).eval()).cuda()
    t = np.load(os.path.join(HERE, 'tokens.npz'))

    class Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, pixel_values, cond):
            return self.m(pixel_values=pixel_values,
                          conditional_embeddings=cond).logits.reshape(1, 352, 352)

    # image path only: the text encoder runs once at startup (its ArgMax also breaks TRT 8.5)
    # traced on the GPU (fp32): the Jetson CPU kernels give NaN, and constant folding would bake it in
    args = (torch.zeros(1, 3, 352, 352).cuda(), torch.from_numpy(t['cond']).cuda())
    torch.onnx.export(Wrap(model), args, os.path.join(HERE, 'clipseg_fp32.onnx'), opset_version=16,
                      input_names=['pixel_values', 'cond'],
                      output_names=['logits'], do_constant_folding=True)
    print('exported clipseg_fp32.onnx')


def quant():
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(os.path.join(HERE, 'clipseg_fp32.onnx'), os.path.join(HERE, 'clipseg_int8.onnx'),
                     weight_type=QuantType.QInt8, op_types_to_quantize=['MatMul', 'Gemm'])
    # Conv stays fp32: ORT's CPU provider has no ConvInteger kernel for int8 weights
    print('wrote clipseg_int8.onnx')


if __name__ == '__main__':
    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    cmd = sys.argv[1]
    if cmd == 'pilot':
        pilot(os.path.join(HERE, 'data', 'images'))
    elif cmd == 'tokens':
        tokens(sys.argv[3] if len(sys.argv) > 3 else 'a colored box')
    elif cmd == 'export':
        export()
    elif cmd == 'quant':
        quant()
