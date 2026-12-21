"""Find solid-color house boxes in a camera image with HSV thresholds.

No ROS, so it can be unit tested anywhere (needs numpy and OpenCV).
Per color: threshold -> clean up the mask -> contours -> boxes, then drop blobs that do
not look like a box standing on the floor (too small, hollow, too thin, above the horizon).
"""

from dataclasses import dataclass
from typing import List, Mapping, Sequence

import cv2
import numpy as np

from house_vision.color_classifier import ColorRange, colors_from_params, flatten

# Tuning parameters of HsvDetector that can come from config/house_vision.yaml
DETECTOR_PARAMS = ('process_width', 'min_area_frac', 'min_fill', 'aspect_min', 'aspect_max',
                   'horizon_frac', 'blur', 'kernel')


@dataclass
class Detection:
    color: str
    confidence: float     # share of the box filled with the color (0-1)
    x: int                # bounding box in pixels of the full input image
    y: int
    width: int
    height: int
    mask_fraction: float  # same as confidence for HSV; kept apart for other backends

    @property
    def bottom(self) -> int:
        return self.y + self.height

    @property
    def center_x(self) -> float:
        return self.x + self.width / 2.0


class HsvDetector:
    """detect(bgr) -> list of Detection, biggest first.

    process_width: the image is shrunk to this width first (speed); boxes are scaled back.
    min_area_frac: smallest blob, as a share of the image area.
    min_fill: smallest share of the bounding box that must have the color (solid box,
        not tape or an outline).
    aspect_min/max: allowed width / height of the box.
    horizon_frac: the bottom of a house (where it meets the floor) must be below this row,
        as a share of the image height. 0.5 = image center = level camera. 0 disables it.
    """

    def __init__(self, colors: Sequence[ColorRange], process_width: int = 320,
                 min_area_frac: float = 0.003, min_fill: float = 0.5,
                 aspect_min: float = 0.25, aspect_max: float = 4.0,
                 horizon_frac: float = 0.5, blur: int = 5, kernel: int = 5):
        if not colors:
            raise ValueError('need at least one color')
        self.colors = list(colors)
        self.process_width = process_width
        self.min_area_frac = min_area_frac
        self.min_fill = min_fill
        self.aspect_min = aspect_min
        self.aspect_max = aspect_max
        self.horizon_frac = horizon_frac
        self.blur = blur | 1 if blur > 0 else 0
        self.kernel = np.ones((kernel, kernel), np.uint8) if kernel > 0 else None

    def masks(self, bgr: np.ndarray):
        """(scale, {color name: mask}) on the shrunk image. Also used by the debug tools."""
        h, w = bgr.shape[:2]
        scale = min(1.0, self.process_width / float(w))
        small = cv2.resize(bgr, (round(w * scale), round(h * scale)),
                           interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr
        if self.blur:
            small = cv2.GaussianBlur(small, (self.blur, self.blur), 0)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        out = {}
        for color in self.colors:
            mask = color.mask(hsv)
            if self.kernel is not None:
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
            out[color.name] = mask
        return scale, out

    def detect(self, bgr: np.ndarray) -> List[Detection]:
        scale, masks = self.masks(bgr)
        found = []
        for name, mask in masks.items():
            mh, mw = mask.shape
            min_area = self.min_area_frac * mh * mw
            # [-2] picks the contours in both OpenCV 3 (3 values) and 4 (2 values)
            contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
            for contour in contours:
                if cv2.contourArea(contour) < min_area:
                    continue
                x, y, w, h = cv2.boundingRect(contour)
                fill = float(np.count_nonzero(mask[y:y + h, x:x + w])) / (w * h)
                if fill < self.min_fill:
                    continue
                if not self.aspect_min <= w / float(h) <= self.aspect_max:
                    continue
                if self.horizon_frac > 0 and y + h <= self.horizon_frac * mh:
                    continue
                found.append(Detection(
                    name, round(fill, 3),
                    int(round(x / scale)), int(round(y / scale)),
                    int(round(w / scale)), int(round(h / scale)), round(fill, 3)))
        found.sort(key=lambda d: d.width * d.height, reverse=True)
        return found


def detector_from_params(params: Mapping) -> HsvDetector:
    """HsvDetector from the house_detector ros__parameters (nested or flat)."""
    flat = flatten(params)
    return HsvDetector(colors_from_params(flat),
                       **{k: flat[k] for k in DETECTOR_PARAMS if k in flat})


def load_config(path: str, node: str = 'house_detector') -> dict:
    """The ros__parameters of one node from a ROS 2 YAML file (for the offline tools)."""
    try:
        import yaml
    except ImportError:
        raise SystemExit('PyYAML is missing: python -m pip install --user pyyaml')
    with open(path) as f:
        return (yaml.safe_load(f) or {}).get(node, {}).get('ros__parameters', {})


# BGR colors for drawing; anything else is drawn white.
_DRAW = {'red': (0, 0, 255), 'green': (0, 200, 0), 'blue': (255, 80, 0),
         'yellow': (0, 220, 220), 'orange': (0, 140, 255), 'purple': (200, 0, 160)}


def annotate(bgr: np.ndarray, detections: Sequence[Detection],
             horizon_frac: float = 0.0) -> np.ndarray:
    """Copy of the image with the boxes, labels and (optional) horizon line drawn."""
    out = bgr.copy()
    if horizon_frac > 0:
        row = int(horizon_frac * out.shape[0])
        cv2.line(out, (0, row), (out.shape[1] - 1, row), (200, 200, 200), 1)
    for d in detections:
        c = _DRAW.get(d.color, (255, 255, 255))
        cv2.rectangle(out, (d.x, d.y), (d.x + d.width - 1, d.y + d.height - 1), c, 2)
        label = f'{d.color} {d.confidence:.2f}'
        ty = d.y - 6 if d.y > 18 else d.y + d.height + 16
        cv2.putText(out, label, (d.x, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(out, label, (d.x, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1)
    return out
