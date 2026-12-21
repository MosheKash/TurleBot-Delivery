"""Shared CLIPSeg pre/post-processing in plain numpy + PIL (no torch, no transformers).

Matches CIDAS/clipseg-rd64-refined's CLIPSegProcessor: resize to 352x352 bilinear, scale to
0-1, normalize with the ImageNet mean/std. Text tokens are made once by clipseg_prep.py and
stored in tokens.npz, so the TensorRT and ONNX workers never import torch (which would load the
1+ GB CUDA runtime and hide the memory saving we want to measure).
"""
import numpy as np
from PIL import Image

SIZE = 352
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def preprocess(path_or_img):
    img = Image.open(path_or_img).convert('RGB') if isinstance(path_or_img, str) else path_or_img
    x = np.asarray(img.resize((SIZE, SIZE), Image.BILINEAR), np.float32) / 255.0
    x = (x - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])  # 1x3x352x352


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x.astype(np.float32)))


def prob_u8(logits):
    """352x352 logits -> uint8 probability map (0-255), what the workers save."""
    return (sigmoid(np.asarray(logits).reshape(SIZE, SIZE)) * 255 + 0.5).astype(np.uint8)
