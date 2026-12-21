"""Camera + LiDAR fusion: where is each detected house? (no ROS here)

The camera gives a good direction but a poor distance; the LiDAR gives a good distance but
no color. For each house box:

1. Direction: the box's left/right edges (inset a little) give an angle span seen from the
   camera (pinhole model from the horizontal field of view).
2. LiDAR: scan points (moved into base_link) whose direction from the camera falls inside
   that span are grouped by distance; a group is the house face.
3. Camera-only distance ("ground" estimate): with the camera height and tilt known, the row of
   the box bottom gives the distance along the floor. Used to pick the right LiDAR group, to
   reject the LiDAR when it only sees the wall behind a house that is lower than the scan
   plane, and as a fallback range when the LiDAR has nothing.

All positions are in base_link (x forward, y left, REP 103). Result:
    range_m      horizontal distance from the base_link origin to the house face
    bearing_rad  direction of that point from base_link, left positive
    x, y         that point
    source       'lidar' | 'camera' | 'none'
"""

from dataclasses import dataclass
import math
from typing import Optional, Sequence

NAN = float('nan')


@dataclass
class Scan:
    """The parts of a sensor_msgs/LaserScan that fusion needs."""
    angle_min: float
    angle_increment: float
    ranges: Sequence[float]


@dataclass
class Fused:
    bearing_rad: float
    range_m: float
    x: float
    y: float
    source: str                   # lidar | camera | none
    lidar_points: int = 0         # points in the chosen LiDAR group
    ground_range_m: float = NAN   # camera-only estimate (from base_link), NaN if none


@dataclass
class Geometry:
    """Camera and LiDAR placement in base_link plus the camera model. Measure on the robot."""
    image_width: int = 640
    image_height: int = 480
    hfov_deg: float = 50.0        # horizontal field of view; MEASURE (C210 value unknown)
    camera_x: float = 0.06        # m, camera lens in base_link
    camera_y: float = 0.0
    camera_z: float = 0.12        # lens height above the floor
    camera_yaw_deg: float = 0.0   # left positive
    camera_tilt_deg: float = 0.0  # down positive
    lidar_x: float = -0.032       # base_scan in base_link (TurtleBot3 Burger URDF)
    lidar_y: float = 0.0
    lidar_yaw_deg: float = 0.0

    @property
    def focal_px(self) -> float:
        return (self.image_width / 2.0) / math.tan(math.radians(self.hfov_deg) / 2.0)


@dataclass
class FusionSettings:
    range_min: float = 0.12       # LDS-02 minimum; closer readings are noise
    range_max: float = 3.5
    edge_inset: float = 0.15      # ignore this share of the box width at each side
    cluster_gap: float = 0.05     # m; points closer than this belong to the same object
    min_points: int = 2           # LiDAR points needed for a group to count
    ground_check: bool = True     # reject LiDAR groups far from the camera-only estimate
    ground_tolerance: float = 0.4  # allowed |lidar - ground| as a share of the ground range
    ground_tolerance_min: float = 0.15  # m, never stricter than this


def column_bearing(u: float, geo: Geometry) -> float:
    """Direction (rad, left positive) of image column u, seen from the camera, in base_link."""
    cx = geo.image_width / 2.0
    return math.radians(geo.camera_yaw_deg) - math.atan((u - cx) / geo.focal_px)


def ground_point(u: float, v_bottom: float, geo: Geometry):
    """Floor point under image pixel (u, v_bottom) in base_link, or None above the horizon."""
    f = geo.focal_px
    down = math.radians(geo.camera_tilt_deg) + math.atan((v_bottom - geo.image_height / 2.0) / f)
    if down <= math.radians(1.0):
        return None
    forward = geo.camera_z / math.tan(down)       # along the camera's heading, on the floor
    side = -forward * (u - geo.image_width / 2.0) / f
    yaw = math.radians(geo.camera_yaw_deg)
    x = geo.camera_x + forward * math.cos(yaw) - side * math.sin(yaw)
    y = geo.camera_y + forward * math.sin(yaw) + side * math.cos(yaw)
    return x, y


def scan_points(scan: Scan, geo: Geometry, settings: FusionSettings):
    """Valid scan points as (x, y) in base_link."""
    yaw = math.radians(geo.lidar_yaw_deg)
    pts = []
    for i, r in enumerate(scan.ranges):
        if not (settings.range_min <= r <= settings.range_max):  # also drops NaN and inf
            continue
        a = scan.angle_min + i * scan.angle_increment + yaw
        pts.append((geo.lidar_x + r * math.cos(a), geo.lidar_y + r * math.sin(a)))
    return pts


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def _groups(points, geo: Geometry, gap: float):
    """Split points (sorted by distance from the camera) where the distance jumps by > gap."""
    def dist(p):
        return math.hypot(p[0] - geo.camera_x, p[1] - geo.camera_y)
    points = sorted(points, key=dist)
    groups, current, last = [], [], None
    for p in points:
        d = dist(p)
        if current and d - last > gap:
            groups.append(current)
            current = []
        current.append(p)
        last = d
    if current:
        groups.append(current)
    return groups


def _median(values):
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def fuse_box(x: int, y: int, width: int, height: int, scan: Optional[Scan],
             geo: Geometry, settings: FusionSettings = FusionSettings()) -> Fused:
    """Where is the house in this box (pixels of the full image)?"""
    inset = settings.edge_inset * width
    left = column_bearing(x + inset, geo)            # larger angle (left positive)
    right = column_bearing(x + width - inset, geo)
    center_u = x + width / 2.0

    # Camera-only estimate; not trusted when the box bottom is at the image edge (cut off).
    ground = None
    if y + height < geo.image_height - 2:
        ground = ground_point(center_u, y + height, geo)
    ground_range = math.hypot(*ground) if ground else NAN

    chosen = None
    if scan is not None:
        inside = []
        for px, py in scan_points(scan, geo, settings):
            if px <= geo.camera_x:
                continue                             # behind the camera
            b = _wrap(math.atan2(py - geo.camera_y, px - geo.camera_x))
            if right <= b <= left:
                inside.append((px, py))
        groups = [g for g in _groups(inside, geo, settings.cluster_gap)
                  if len(g) >= settings.min_points]
        if groups and ground and settings.ground_check:
            tol = max(settings.ground_tolerance_min, settings.ground_tolerance * ground_range)

            def off(g):
                return abs(math.hypot(_median([p[0] for p in g]), _median([p[1] for p in g]))
                           - ground_range)
            groups = [g for g in groups if off(g) <= tol]
            groups.sort(key=off)
        if groups:
            chosen = groups[0]                       # nearest group, or best match to ground

    if chosen:
        px = _median([p[0] for p in chosen])
        py = _median([p[1] for p in chosen])
        return Fused(math.atan2(py, px), math.hypot(px, py), px, py, 'lidar',
                     len(chosen), ground_range)
    if ground:
        gx, gy = ground
        return Fused(math.atan2(gy, gx), ground_range, gx, gy, 'camera', 0, ground_range)
    return Fused(column_bearing(center_u, geo), NAN, NAN, NAN, 'none')


def geometry_from_params(params: dict) -> Geometry:
    """Geometry from flat ROS-style parameters (missing ones keep their defaults)."""
    geo = Geometry()
    for name in Geometry.__dataclass_fields__:
        if name in params:
            setattr(geo, name, type(getattr(geo, name))(params[name]))
    return geo


def settings_from_params(params: dict) -> FusionSettings:
    s = FusionSettings()
    for name in FusionSettings.__dataclass_fields__:
        key = 'fusion_' + name
        if key in params:
            setattr(s, name, type(getattr(s, name))(params[key]))
    return s
