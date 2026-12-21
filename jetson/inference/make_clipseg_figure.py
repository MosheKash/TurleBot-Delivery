"""Save one image per CLIPSeg prompt with everything outside the mask darkened."""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor

MODEL_ID = "CIDAS/clipseg-rd64-refined"
PROMPTS = ["a cat", "a remote control", "a blanket", "a couch"]

processor = CLIPSegProcessor.from_pretrained(MODEL_ID)
model = CLIPSegForImageSegmentation.from_pretrained(MODEL_ID).cuda().half().eval()
image = Image.open("assets/cats.jpg").convert("RGB")
inp = processor(text=PROMPTS, images=[image] * len(PROMPTS), padding=True,
                return_tensors="pt")
inp = {k: v.cuda() for k, v in inp.items()}
inp["pixel_values"] = inp["pixel_values"].half()
with torch.no_grad():
    logits = model(**inp, interpolate_pos_encoding=True).logits
logits = logits.view(len(PROMPTS), 1, *logits.shape[-2:]).float()
masks = F.interpolate(logits, size=image.size[::-1], mode="bilinear").sigmoid()
masks = masks.cpu().numpy()[:, 0]

img = np.asarray(image).astype(np.float32)
small = (320, 240)
image.resize(small).save("results/fig_original.jpg", quality=85)
for p, m in zip(PROMPTS, masks):
    out = img * (0.15 + 0.85 * m[..., None])
    name = p.replace("a ", "").replace(" ", "_")
    Image.fromarray(out.clip(0, 255).astype(np.uint8)).resize(small).save(
        f"results/fig_mask_{name}.jpg", quality=85)
    print(p, f"mask>0.5 covers {100 * (m > 0.5).mean():.1f}% of the image")
