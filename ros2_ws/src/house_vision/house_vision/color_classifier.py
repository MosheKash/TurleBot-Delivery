"""House colors as HSV ranges, and classifying pixels into them.

No ROS, so it can be unit tested anywhere (needs numpy and OpenCV).
OpenCV HSV: hue 0-179 (degrees / 2), saturation and value 0-255.
Red wraps around hue 0, so a color can have several hue ranges.
"""

from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence, Tuple

import cv2
import numpy as np

UNKNOWN = 'unknown'

# Starting values for colored paper / painted boxes under lab light. Tune with
# tools/calibrate_colors.py on real frames and put the result in config/house_vision.yaml.
# v_min 90: the lab's black table is greenish-teal but dark (V about 55); the blocks
# measured V above 170, shadowed sides down to about 70 (2026-11-05 frames).
DEFAULT_COLORS: Dict[str, dict] = {
    'red': {'hue': [0, 8, 170, 179], 's_min': 100, 'v_min': 90},
    'green': {'hue': [40, 85], 's_min': 80, 'v_min': 90},
    'blue': {'hue': [95, 130], 's_min': 100, 'v_min': 90},
}


@dataclass(frozen=True)
class ColorRange:
    name: str
    hues: Tuple[Tuple[int, int], ...]   # inclusive (lo, hi) pairs, 0-179
    s_min: int
    v_min: int
    v_max: int = 255   # lab 2026-11-19: dark houses vs bright cardboard of the same hue
    s_max: int = 255   # lab 2026-11-19: dull purple vs saturated red of the same hue

    def mask(self, hsv: np.ndarray) -> np.ndarray:
        """uint8 mask (0/255) of the pixels of an HSV image that have this color."""
        out = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in self.hues:
            out |= cv2.inRange(hsv, (lo, self.s_min, self.v_min), (hi, self.s_max, self.v_max))
        return out


def parse_color(name: str, hue: Sequence[int], s_min: int, v_min: int,
                v_max: int = 255, s_max: int = 255) -> ColorRange:
    hue = [int(h) for h in hue]
    if not hue or len(hue) % 2:
        raise ValueError(f'{name}: hue must be pairs [lo, hi, lo, hi, ...], got {hue}')
    pairs = tuple((hue[i], hue[i + 1]) for i in range(0, len(hue), 2))
    for lo, hi in pairs:
        if not 0 <= lo <= hi <= 179:
            raise ValueError(f'{name}: hue range {lo}-{hi} must be within 0-179 and lo <= hi')
    if not (0 <= int(s_min) <= 255 and 0 <= int(v_min) <= 255):
        raise ValueError(f'{name}: s_min and v_min must be 0-255')
    if not int(v_min) <= int(v_max) <= 255:
        raise ValueError(f'{name}: v_max must be v_min-255')
    if not int(s_min) <= int(s_max) <= 255:
        raise ValueError(f'{name}: s_max must be s_min-255')
    return ColorRange(name, pairs, int(s_min), int(v_min), int(v_max), int(s_max))


def flatten(params: Mapping, prefix: str = '') -> Dict[str, object]:
    """{'red': {'hue': [..]}} -> {'red.hue': [..]}, the way ROS names nested parameters."""
    out: Dict[str, object] = {}
    for key, value in params.items():
        name = prefix + str(key)
        if isinstance(value, Mapping):
            out.update(flatten(value, name + '.'))
        else:
            out[name] = value
    return out


def colors_from_params(params: Mapping) -> List[ColorRange]:
    """Build the color table from flat ROS-style parameters:

        colors: [red, green, blue]
        red.hue: [0, 8, 170, 179]    red.s_min: 100    red.v_min: 60

    A color without its own entries uses DEFAULT_COLORS, so adding a known color is one word.
    """
    flat = flatten(params)
    names = list(flat.get('colors') or DEFAULT_COLORS)
    table = []
    for name in names:
        base = DEFAULT_COLORS.get(name, {})
        hue = flat.get(f'{name}.hue', base.get('hue'))
        if hue is None:
            raise ValueError(f'color {name!r} has no {name}.hue parameter and no default')
        table.append(parse_color(name, hue,
                                 flat.get(f'{name}.s_min', base.get('s_min', 80)),
                                 flat.get(f'{name}.v_min', base.get('v_min', 40)),
                                 flat.get(f'{name}.v_max', base.get('v_max', 255)),
                                 flat.get(f'{name}.s_max', base.get('s_max', 255))))
    if len({c.name for c in table}) != len(table):
        raise ValueError(f'duplicate color names in {names}')
    return table


def classify(hsv_pixels: np.ndarray, table: Sequence[ColorRange],
             min_fraction: float = 0.3) -> Tuple[str, float]:
    """Majority color of some HSV pixels (any shape, last axis = 3).

    Returns (color, fraction of the pixels in that color), or (UNKNOWN, best fraction)
    when no color reaches `min_fraction`.
    """
    px = np.asarray(hsv_pixels, np.uint8).reshape(-1, 1, 3)
    if px.shape[0] == 0:
        return UNKNOWN, 0.0
    best, best_frac = UNKNOWN, 0.0
    for color in table:
        frac = float(np.count_nonzero(color.mask(px))) / px.shape[0]
        if frac > best_frac:
            best, best_frac = color.name, frac
    return (best if best_frac >= min_fraction else UNKNOWN), best_frac
