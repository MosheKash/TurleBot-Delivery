import math

from house_vision.fusion import (FusionSettings, Geometry, Scan, column_bearing, fuse_box,
                                 geometry_from_params, ground_point, settings_from_params)

GEO = Geometry()                      # 640x480, 50 deg, camera 6 cm ahead, 12 cm up, level


def fake_scan(faces=(), wall_x=2.5, geo=GEO, n=360):
    """1-degree scan from base_scan. faces: [(x, y_right, y_left)] vertical faces in base_link
    (a house front at distance x spanning y_right..y_left); a wall at x = wall_x ahead."""
    ranges = []
    for i in range(n):
        a = i * 2 * math.pi / n
        c, s = math.cos(a), math.sin(a)
        best = float('inf')
        for fx, y0, y1 in list(faces) + [(wall_x, -10.0, 10.0)]:
            if c <= 1e-6:
                continue
            t = (fx - geo.lidar_x) / c
            y = geo.lidar_y + t * s
            if t > 0 and y0 <= y <= y1:
                best = min(best, t)
        ranges.append(best)
    return Scan(0.0, 2 * math.pi / n, ranges)


def box_for(face_x, y_right, y_left, geo=GEO, bottom=True):
    """Image box (x, y, w, h) of a house front at face_x spanning y_right..y_left, standing on
    the floor (bottom row from the camera height)."""
    f = geo.focal_px

    def col(py):
        return geo.image_width / 2 - f * (py - geo.camera_y) / (face_x - geo.camera_x)
    u0, u1 = col(y_left), col(y_right)
    v_bottom = geo.image_height / 2 + f * geo.camera_z / (face_x - geo.camera_x)
    if not bottom:
        v_bottom = geo.image_height            # cut off at the image bottom
    height = 80
    return int(round(u0)), int(round(v_bottom - height)), int(round(u1 - u0)), height


def near(a, b, tol):
    return abs(a - b) <= tol


def test_column_bearing():
    assert near(column_bearing(320, GEO), 0.0, 1e-9)
    assert near(column_bearing(0, GEO), math.radians(25), 1e-6)       # left edge = +hfov/2
    assert near(column_bearing(640, GEO), -math.radians(25), 1e-6)


def test_ground_point_straight_ahead():
    # Floor 0.5 m ahead of the camera shows at the row f * z / 0.5 below the center.
    v = 240 + GEO.focal_px * GEO.camera_z / 0.5
    x, y = ground_point(320, v, GEO)
    assert near(x, GEO.camera_x + 0.5, 1e-3) and near(y, 0.0, 1e-6)
    assert ground_point(320, 230, GEO) is None             # above the horizon


def test_centered_house_from_lidar():
    face = (0.50, -0.06, 0.06)
    r = fuse_box(*box_for(*face), fake_scan([face]), GEO)
    assert r.source == 'lidar' and r.lidar_points >= 2
    assert near(r.range_m, 0.50, 0.02) and near(r.bearing_rad, 0.0, math.radians(3))


def test_house_off_to_the_left():
    face = (0.60, 0.12, 0.24)           # about 17 deg left
    r = fuse_box(*box_for(*face), fake_scan([face]), GEO)
    assert r.source == 'lidar'
    assert near(r.y, 0.18, 0.03) and near(r.x, 0.60, 0.02)
    assert near(r.bearing_rad, math.atan2(0.18, 0.60), math.radians(3))


def test_short_house_lidar_sees_wall_falls_back_to_camera():
    # House below the scan plane: the scan only has the wall at 2.5 m.
    face = (0.50, -0.06, 0.06)
    r = fuse_box(*box_for(*face), fake_scan([]), GEO)
    assert r.source == 'camera'
    assert near(r.range_m, 0.50, 0.03)


def test_without_ground_check_the_wall_is_used():
    face = (0.50, -0.06, 0.06)
    r = fuse_box(*box_for(*face), fake_scan([]), GEO, FusionSettings(ground_check=False))
    assert r.source == 'lidar' and near(r.range_m, 2.5, 0.05)


def test_box_cut_off_at_bottom_trusts_nearest_lidar_group():
    # Very close house: box bottom at the image edge, so no camera-only estimate.
    face = (0.25, -0.08, 0.08)
    r = fuse_box(*box_for(*face, bottom=False), fake_scan([face]), GEO)
    assert r.source == 'lidar' and near(r.range_m, 0.25, 0.02)
    assert math.isnan(r.ground_range_m)


def test_picks_the_house_not_the_object_behind_it():
    house = (0.50, -0.06, 0.06)
    behind = (1.20, -0.30, 0.30)
    r = fuse_box(*box_for(*house), fake_scan([house, behind]), GEO)
    assert r.source == 'lidar' and near(r.range_m, 0.50, 0.02)


def test_no_scan_and_no_floor_gives_direction_only():
    r = fuse_box(400, 100, 60, 80, None, GEO)        # bottom above the horizon
    assert r.source == 'none' and math.isnan(r.range_m)
    assert near(r.bearing_rad, column_bearing(430, GEO), 1e-9)


def test_out_of_range_readings_are_ignored():
    face = (0.50, -0.06, 0.06)
    scan = fake_scan([face])
    scan.ranges = [0.0 if math.isinf(v) else v for v in scan.ranges]    # LDS-02 zeros
    r = fuse_box(*box_for(*face), scan, GEO)
    assert r.source == 'lidar' and near(r.range_m, 0.50, 0.02)


def test_params():
    geo = geometry_from_params({'hfov_deg': 60.0, 'camera_z': 0.15, 'other': 1})
    assert geo.hfov_deg == 60.0 and geo.camera_z == 0.15 and geo.camera_x == GEO.camera_x
    s = settings_from_params({'fusion_cluster_gap': 0.1, 'fusion_ground_check': False})
    assert s.cluster_gap == 0.1 and s.ground_check is False
