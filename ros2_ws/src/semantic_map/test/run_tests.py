"""python test/run_tests.py   (numpy + OpenCV, no ROS, no pytest)"""
import math, socket, json
import numpy as np
from sim import C, run, score
from semantic_map.server import Server
cam = C.Camera(x=0, y=0)
def test_direction_and_columns():
    u, d = cam.project(np.array([[1, 0], [1, .2], [1, -.2], [-1, 0]]))
    assert abs(u[0] - 320) < 1e-6 and u[1] < 320 < u[2] and u[3] == -1
def test_wall_behind_house_not_labeled():
    p = np.array([[.5, 0], [.5, .01], [.5, .02], [1.5, .0], [1.5, .03]])
    v = C.vote_points(p, [(2, 200, 240)], cam)
    assert (v[:3] == 3).all() and (v[3:] == C.SKIP).all()
def test_overlap_is_skipped():
    assert (C.vote_points(np.array([[1, 0]]), [(0, 200, 240), (1, 250, 150)], cam) == C.SKIP).all()
def test_transform_roundtrip():
    p = np.array([[.3, .4]]); q = C.transform(p, (1, 2, math.pi / 2))
    assert np.allclose(q, [[.6, 2.3]])
def test_clear():
    g = C.VoteGrid(2); g.add(np.zeros((1, 2)), np.array([1])); assert g.v.sum() == 1; g.clear(); assert g.v.sum() == 0
def test_labels_free_standing():
    for kw in ({}, dict(bad=.2), dict(hfov_err=4)):
        _, r, wrong, _, h = score(run(**kw))
        assert all(r[l][0] > .95 for l in (C.HOUSE0, C.HOUSE0 + 1, C.HOUSE0 + 2, C.BORDER)), r
        assert {x['color'] for x in h} == {'red', 'blue', 'green'}
def test_uncolored_wall_touching_house_stays_obstacle():
    # 2026-12-08: camera votes alone color interior objects (nothing colored in the arena is not a
    # house), so a wall the camera sees as green WOULD be labeled green; an uncolored one must not.
    _, r, wrong, dist, _ = score(run(wall_green=False))
    assert r[C.OBSTACLE][0] > .9 and (wrong == 0 or dist.max() <= .025), (r, dist.max())
def test_nested_box_dropped():
    b = [(0, 100, 0, 300, 400), (3, 150, 300, 60, 80), (1, 420, 0, 100, 400), (2, 430, 100, 60, 100)]
    assert C.drop_nested(b) == [(0, 100, 0, 300, 400), (1, 420, 0, 100, 400)]
    # a same-color box inside, or a box only partly overlapping, stays
    assert len(C.drop_nested([(0, 0, 0, 100, 100), (0, 10, 10, 20, 20)])) == 2
    assert len(C.drop_nested([(0, 0, 0, 100, 100), (1, 80, 0, 50, 50)])) == 2
def test_server():
    s = Server(0); c = socket.create_connection(('127.0.0.1', s.port)); s.send({'a': 1})
    assert json.loads(c.makefile().readline()) == {'a': 1}
bad = 0
for n, f in sorted((n, f) for n, f in globals().items() if n.startswith('test_')):
    try: f(); print('ok  ', n)
    except Exception as e: bad += 1; print('FAIL', n, repr(e))
raise SystemExit(bad)
