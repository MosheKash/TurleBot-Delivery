"""Save camera frames to disk for offline tuning (tools/run_offline.py, calibrate_colors.py).

    ros2 run house_vision record_frames --ros-args -p count:=50 -p interval_s:=0.5

Writes the JPEGs exactly as received (no re-encoding) to
`out_dir` (default ~/ros2_ws/data/frames/<date_time>/) and exits after `count` frames.
On the Pi, copy them to a laptop with scp. Mind the Pi's free disk space.
"""

import os
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage


class FrameRecorder(Node):

    def __init__(self):
        super().__init__('record_frames')
        default_dir = os.path.join(os.path.expanduser('~/ros2_ws/data/frames'),
                                   time.strftime('%Y%m%d_%H%M%S'))
        self.out_dir = os.path.expanduser(self.declare_parameter('out_dir', default_dir).value)
        self.count = self.declare_parameter('count', 50).value
        self.interval_s = self.declare_parameter('interval_s', 0.5).value
        topic = self.declare_parameter('topic', '/camera/image/compressed').value
        os.makedirs(self.out_dir, exist_ok=True)
        self.saved = 0
        self.last = 0.0
        self.done = False
        self.create_subscription(CompressedImage, topic, self.on_image, qos_profile_sensor_data)
        self.get_logger().info(f'saving {self.count} frames from {topic} to {self.out_dir}')

    def on_image(self, msg):
        now = time.monotonic()
        if self.done or now - self.last < self.interval_s:
            return
        self.last = now
        ext = 'png' if 'png' in msg.format else 'jpg'
        path = os.path.join(self.out_dir, f'frame_{self.saved:04d}.{ext}')
        with open(path, 'wb') as f:
            f.write(bytes(msg.data))
        self.saved += 1
        if self.saved % 10 == 0 or self.saved == self.count:
            self.get_logger().info(f'{self.saved}/{self.count}')
        self.done = self.saved >= self.count


def main():
    rclpy.init()
    node = FrameRecorder()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.5)
    except KeyboardInterrupt:
        pass
    node.get_logger().info(f'saved {node.saved} frames in {node.out_dir}')
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
