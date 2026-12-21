"""USB camera node (runs on the Pi): publishes JPEG frames for the house detector.

Output:   /camera/image/compressed (sensor_msgs/CompressedImage, JPEG, sensor-data QoS)

A thread reads the camera at full speed so the newest frame is always ready; a timer
encodes and publishes it at `rate_hz` (5 by default: enough for driving slowly, small
enough for Wi-Fi to the Jetson).

House colors only stay stable if the camera stops adjusting itself. With `lock_colors`
the camera runs on auto for `lock_after_s`, then auto exposure is turned off at the value
auto chose (or at `exposure`). White balance is locked only when `white_balance` is set,
because the C210 does not report the value auto white balance chose.
These settings live in the camera itself and survive the node, so they are set every start.
"""

import threading
import time

import cv2
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage

# V4L2 values for CAP_PROP_AUTO_EXPOSURE
_EXPOSURE_MANUAL, _EXPOSURE_AUTO = 1, 3
# Plausible white balance for indoor light; outside this the camera's report is wrong
_WB_MIN_K, _WB_MAX_K = 2800, 9000


class CameraNode(Node):

    def __init__(self):
        super().__init__('camera')
        p = lambda name, default: self.declare_parameter(name, default).value  # noqa: E731
        self.device = p('device', '/dev/video0')
        self.width = p('width', 640)
        self.height = p('height', 480)
        self.frame_id = p('frame_id', 'camera_link')
        self.jpeg_quality = p('jpeg_quality', 70)
        self.lock_colors = p('lock_colors', True)
        self.lock_after_s = p('lock_after_s', 3.0)
        self.white_balance = p('white_balance', 0)   # Kelvin; 0 = stay on auto white balance
        self.exposure = p('exposure', 0)             # 100 us units; 0 = keep what auto chose
        self.gain = p('gain', -1)                    # -1 = leave alone
        rate_hz = p('rate_hz', 5.0)

        self.pub = self.create_publisher(CompressedImage, '/camera/image/compressed',
                                         qos_profile_sensor_data)
        self.lock = threading.Lock()
        self.frame = None
        self.stamp = None
        self.last_sent = None
        self.cap = None
        self.running = True
        self.thread = threading.Thread(target=self.capture_loop, daemon=True)
        self.thread.start()
        self.create_timer(1.0 / rate_hz, self.publish)

    def open(self):
        dev = int(self.device) if str(self.device).isdigit() else self.device
        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        if not cap.isOpened():
            return None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        # Start from auto every time: the camera remembers the last node's manual values.
        cap.set(cv2.CAP_PROP_AUTO_WB, 1)
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, _EXPOSURE_AUTO)
        if self.gain >= 0:
            cap.set(cv2.CAP_PROP_GAIN, self.gain)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.get_logger().info(f'opened {self.device} at {w}x{h}')
        return cap

    def lock_settings(self, cap):
        # The C210 does not report the white balance auto chose: it returns a stale stored
        # value (seen 2026-11-05: 0 K, which tinted every frame cyan, then 6160 K every run).
        # So white balance is only locked at a configured value. Exposure is reported live.
        wb = self.white_balance
        exposure = self.exposure or int(cap.get(cv2.CAP_PROP_EXPOSURE))
        if _WB_MIN_K <= wb <= _WB_MAX_K:
            cap.set(cv2.CAP_PROP_AUTO_WB, 0)
            cap.set(cv2.CAP_PROP_WB_TEMPERATURE, wb)
        elif wb:
            self.get_logger().warn(f'white_balance {wb} K is outside {_WB_MIN_K}-{_WB_MAX_K}; '
                                   f'leaving auto white balance on')
        if exposure >= 1:
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, _EXPOSURE_MANUAL)
            cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
        else:
            self.get_logger().warn(f'camera reported exposure {exposure}; leaving auto exposure on')
        self.get_logger().info(
            f'auto white balance {int(cap.get(cv2.CAP_PROP_AUTO_WB))} '
            f'({int(cap.get(cv2.CAP_PROP_WB_TEMPERATURE))} K), '
            f'auto exposure {int(cap.get(cv2.CAP_PROP_AUTO_EXPOSURE)) == _EXPOSURE_AUTO} '
            f'({int(cap.get(cv2.CAP_PROP_EXPOSURE))}), gain {int(cap.get(cv2.CAP_PROP_GAIN))}')

    def capture_loop(self):
        warned = False
        while self.running:
            if self.cap is None:
                self.cap = self.open()
                if self.cap is None:
                    if not warned:
                        self.get_logger().error(f'cannot open {self.device}; retrying every 2 s')
                        warned = True
                    time.sleep(2.0)
                    continue
                warned = False
                lock_at = time.monotonic() + self.lock_after_s if self.lock_colors else None
            ok, frame = self.cap.read()
            if not ok:
                self.get_logger().warn('camera read failed; reopening')
                self.cap.release()
                self.cap = None
                time.sleep(1.0)
                continue
            stamp = self.get_clock().now().to_msg()
            with self.lock:
                self.frame, self.stamp = frame, stamp
            if lock_at is not None and time.monotonic() >= lock_at:
                self.lock_settings(self.cap)
                lock_at = None

    def publish(self):
        with self.lock:
            frame, stamp = self.frame, self.stamp
        if frame is None or stamp is self.last_sent:
            return
        self.last_sent = stamp
        ok, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        if not ok:
            return
        msg = CompressedImage()
        msg.header.stamp = stamp
        msg.header.frame_id = self.frame_id
        msg.format = 'jpeg'
        msg.data = jpeg.tobytes()
        self.pub.publish(msg)

    def destroy_node(self):
        self.running = False
        self.thread.join(timeout=2.0)
        if self.cap is not None:
            self.cap.release()
        super().destroy_node()


def main():
    rclpy.init()
    node = CameraNode()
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
