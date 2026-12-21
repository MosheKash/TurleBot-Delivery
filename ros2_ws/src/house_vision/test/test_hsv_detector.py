import pathlib

import numpy as np

from house_vision.color_classifier import colors_from_params
from house_vision.hsv_detector import HsvDetector, annotate, detector_from_params, load_config

CONFIG = pathlib.Path(__file__).resolve().parents[1] / 'config' / 'house_vision.yaml'

TABLE = colors_from_params({'colors': ['red', 'green', 'blue']})
RED, GREEN, BLUE = (0, 0, 200), (0, 180, 0), (200, 60, 0)


def scene(boxes=(), size=(480, 640), floor=(120, 120, 120), noise=0):
    """Gray image with filled boxes: boxes = [(x, y, w, h, bgr), ...]."""
    img = np.empty(size + (3,), np.uint8)
    img[:] = floor
    for x, y, w, h, bgr in boxes:
        img[y:y + h, x:x + w] = bgr
    if noise:
        rng = np.random.default_rng(0)
        img = np.clip(img + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    return img


def close(a, b, tol=6):
    return abs(a - b) <= tol


def test_finds_each_color_with_its_box():
    for bgr, name in [(RED, 'red'), (GREEN, 'green'), (BLUE, 'blue')]:
        (d,) = HsvDetector(TABLE).detect(scene([(200, 220, 120, 160, bgr)]))
        assert d.color == name
        assert close(d.x, 200) and close(d.y, 220) and close(d.width, 120) and close(d.height, 160)
        assert d.confidence > 0.9


def test_empty_scenes():
    det = HsvDetector(TABLE)
    assert det.detect(scene()) == []
    assert det.detect(scene(floor=(255, 255, 255))) == []
    assert det.detect(scene(floor=(0, 0, 0), noise=8)) == []


def test_two_houses_biggest_first():
    found = HsvDetector(TABLE).detect(scene([(40, 250, 80, 100, GREEN),
                                             (300, 200, 200, 200, RED)]))
    assert [d.color for d in found] == ['red', 'green']


def test_noise_tolerated():
    (d,) = HsvDetector(TABLE).detect(scene([(250, 200, 140, 140, BLUE)], noise=12))
    assert d.color == 'blue' and close(d.width, 140, 10)


def test_small_speck_ignored():
    assert HsvDetector(TABLE).detect(scene([(300, 300, 8, 8, RED)])) == []


def test_box_above_horizon_ignored():
    det = HsvDetector(TABLE, horizon_frac=0.5)
    assert det.detect(scene([(300, 20, 100, 150, RED)])) == []      # bottom at row 170 < 240
    assert len(det.detect(scene([(300, 150, 100, 150, RED)]))) == 1  # bottom at row 300
    assert len(HsvDetector(TABLE, horizon_frac=0).detect(
        scene([(300, 20, 100, 150, RED)]))) == 1


def test_tape_outline_and_strip_ignored():
    outline = scene([(100, 260, 400, 6, GREEN), (100, 454, 400, 6, GREEN),
                     (100, 260, 6, 200, GREEN), (494, 260, 6, 200, GREEN)])
    assert HsvDetector(TABLE).detect(outline) == []
    strip = scene([(0, 400, 640, 20, BLUE)])  # long thin floor tape
    assert HsvDetector(TABLE).detect(strip) == []


def test_box_cut_by_image_edge_still_found():
    (d,) = HsvDetector(TABLE).detect(scene([(500, 200, 200, 200, GREEN)]))  # runs off the right
    assert d.color == 'green' and close(d.x + d.width, 640)


def test_config_file_builds_detector():
    det = detector_from_params(load_config(str(CONFIG)))
    assert [c.name for c in det.colors] == ['red', 'green', 'blue', 'purple']
    assert det.horizon_frac == 0.50 and det.process_width == 320
    # The real green house is dark (V about 46); the config's v_max rejects bright green.
    (d,) = det.detect(scene([(200, 220, 120, 160, (35, 75, 30))]))
    assert d.color == 'green'
    assert det.detect(scene([(200, 220, 120, 160, GREEN)])) == []


def test_annotate_keeps_input():
    img = scene([(200, 220, 120, 160, RED)])
    before = img.copy()
    out = annotate(img, HsvDetector(TABLE).detect(img), horizon_frac=0.5)
    assert out.shape == img.shape and (img == before).all() and (out != img).any()
