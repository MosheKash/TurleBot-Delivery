"""House detector node (Pi or Jetson): camera frames in, colored houses out.

Inputs:   /camera/image/compressed (sensor_msgs/CompressedImage, from camera_node)
          /scan (sensor_msgs/LaserScan), for the distance to each house
Outputs:  /vision/houses (delivery_interfaces/HouseDetectionArray), one per processed frame,
              also when empty; biggest house first
          /vision/debug/compressed (sensor_msgs/CompressedImage) frame with the boxes drawn;
              only encoded while someone subscribes

Parameters: the `house_detector` section of config/house_vision.yaml (colors, HSV ranges,
shape filters; read the same way as tools/run_offline.py), plus image_topic, frame_id,
debug_image, scan_topic, max_scan_age_s, and the camera/LiDAR geometry and fusion_* settings
of house_vision/fusion.py. A scan older than max_scan_age_s is not used (range from the
camera only, or none).
"""

import math
import time

import cv2
from delivery_interfaces.msg import HouseDetection, HouseDetectionArray
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CompressedImage, LaserScan

from house_vision.fusion import Scan, fuse_box, geometry_from_params, settings_from_params
from house_vision.hsv_detector import annotate, detector_from_params

NAN = float('nan')


class HouseDetectorNode(Node):

    def __init__(self):
        # Colors are named in the YAML (red.hue, ...), so take every parameter given.
        super().__init__('house_detector', automatically_declare_parameters_from_overrides=True)
        image_topic = self.param('image_topic', '/camera/image/compressed')
        self.frame_id = self.param('frame_id', 'base_link')
        self.debug_image = self.param('debug_image', True)
        scan_topic = self.param('scan_topic', '/scan')
        self.max_scan_age = self.param('max_scan_age_s', 0.5)
        params = {name: p.value for name, p in self.get_parameters_by_prefix('').items()}
        self.detector = detector_from_params(params)
        self.geometry = geometry_from_params(params)
        self.fusion = settings_from_params(params)
        self.scan = None              # (receive time, Scan)
        self.create_subscription(LaserScan, scan_topic, self.on_scan, qos_profile_sensor_data)

        self.pub = self.create_publisher(HouseDetectionArray, '/vision/houses', 10)
        self.debug_pub = self.create_publisher(CompressedImage, '/vision/debug/compressed',
                                               qos_profile_sensor_data)
        self.create_subscription(CompressedImage, image_topic, self.on_image,
                                 qos_profile_sensor_data)
        self.frames = 0
        self.busy_s = 0.0
        self.create_timer(30.0, self.report)
        self.get_logger().info(
            f'colors {[c.name for c in self.detector.colors]}, listening on {image_topic} '
            f'and {scan_topic}; camera {self.geometry.camera_z:.2f} m up, '
            f'hfov {self.geometry.hfov_deg:.0f} deg')

    def param(self, name, default):
        if not self.has_parameter(name):
            self.declare_parameter(name, default)
        return self.get_parameter(name).value

    def on_scan(self, msg):
        self.scan = (time.monotonic(),
                     Scan(msg.angle_min, msg.angle_increment, list(msg.ranges)))

    def current_scan(self):
        if self.scan and time.monotonic() - self.scan[0] <= self.max_scan_age:
            return self.scan[1]
        return None

    def on_image(self, msg):
        start = time.monotonic()
        img = cv2.imdecode(np.frombuffer(bytes(msg.data), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            self.get_logger().warn(f'cannot decode a {msg.format!r} image', throttle_duration_sec=10.0)
            return
        found = self.detector.detect(img)
        scan = self.current_scan() if found else None

        out = HouseDetectionArray()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = self.frame_id
        out.backend = 'hsv'
        for d in found:
            h = HouseDetection()
            h.color = d.color
            h.confidence = float(d.confidence)
            h.x, h.y, h.width, h.height = d.x, d.y, d.width, d.height
            h.mask_fraction = float(d.mask_fraction)
            f = fuse_box(d.x, d.y, d.width, d.height, scan, self.geometry, self.fusion)
            h.bearing_rad = float(f.bearing_rad)
            h.range_m = float(f.range_m)
            h.position.x, h.position.y = float(f.x), float(f.y)
            h.position.z = 0.0 if f.source != 'none' else NAN
            h.range_source = f.source
            out.houses.append(h)
        captured = Time.from_msg(msg.header.stamp)
        out.latency_s = max(0.0, (self.get_clock().now() - captured).nanoseconds * 1e-9)
        self.pub.publish(out)

        if self.debug_image and self.debug_pub.get_subscription_count() > 0:
            ok, jpeg = cv2.imencode('.jpg', annotate(img, found, self.detector.horizon_frac),
                                    [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ok:
                dbg = CompressedImage()
                dbg.header = msg.header
                dbg.format = 'jpeg'
                dbg.data = jpeg.tobytes()
                self.debug_pub.publish(dbg)
        self.frames += 1
        self.busy_s += time.monotonic() - start

    def report(self):
        if self.frames:
            self.get_logger().info(
                f'{self.frames / 30.0:.1f} frames/s, {1000 * self.busy_s / self.frames:.0f} ms each')
        else:
            self.get_logger().warn('no camera frames in the last 30 s')
        self.frames, self.busy_s = 0, 0.0


def main():
    rclpy.init()
    node = HouseDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
