import cv2
import numpy as np

from house_vision.color_classifier import (
    DEFAULT_COLORS, UNKNOWN, classify, colors_from_params, flatten, parse_color)

TABLE = colors_from_params({'colors': ['red', 'green', 'blue']})


def hsv_of(bgr):
    return cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0, 0]


def patch(bgr, n=100):
    return np.tile(hsv_of(bgr), (n, 1))


def test_defaults_cover_red_green_blue():
    assert [c.name for c in TABLE] == ['red', 'green', 'blue']
    assert TABLE[0].hues == ((0, 8), (170, 179))


def test_classify_pure_colors():
    assert classify(patch((0, 0, 200)), TABLE)[0] == 'red'
    assert classify(patch((0, 180, 0)), TABLE)[0] == 'green'
    assert classify(patch((200, 60, 0)), TABLE)[0] == 'blue'


def test_red_wraps_around_hue_zero():
    # BGR (40, 0, 200): pinkish red, hue about 174
    assert hsv_of((40, 0, 200))[0] > 170
    assert classify(patch((40, 0, 200)), TABLE)[0] == 'red'


def test_gray_white_black_are_unknown():
    for bgr in [(128, 128, 128), (255, 255, 255), (10, 10, 10)]:
        assert classify(patch(bgr), TABLE)[0] == UNKNOWN


def test_majority_and_fraction():
    px = np.concatenate([patch((0, 180, 0), 70), patch((128, 128, 128), 30)])
    color, frac = classify(px, TABLE)
    assert color == 'green' and abs(frac - 0.7) < 1e-6
    assert classify(px, TABLE, min_fraction=0.8)[0] == UNKNOWN


def test_empty_input():
    assert classify(np.zeros((0, 3), np.uint8), TABLE) == (UNKNOWN, 0.0)


def test_params_nested_and_flat_agree():
    nested = {'colors': ['green'], 'green': {'hue': [50, 70], 's_min': 90}}
    assert flatten(nested) == {'colors': ['green'], 'green.hue': [50, 70], 'green.s_min': 90}
    (green,) = colors_from_params(nested)
    assert green.hues == ((50, 70),) and green.s_min == 90
    assert green.v_min == DEFAULT_COLORS['green']['v_min']


def test_new_color_needs_hue():
    try:
        colors_from_params({'colors': ['teal']})
    except ValueError as e:
        assert 'teal' in str(e)
    else:
        raise AssertionError('expected ValueError')
    (teal,) = colors_from_params({'colors': ['teal'], 'teal.hue': [85, 95]})
    assert teal.hues == ((85, 95),)


def test_bad_ranges_rejected():
    for hue in ([10], [20, 10], [0, 200], []):
        try:
            parse_color('x', hue, 80, 40)
        except ValueError:
            continue
        raise AssertionError(f'hue {hue} should be rejected')
