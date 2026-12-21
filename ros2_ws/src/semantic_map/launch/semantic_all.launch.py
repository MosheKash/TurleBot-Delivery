"""Camera + house detector (tuned colors) + semantic mapper. Start SLAM separately.

    ros2 launch semantic_map semantic_all.launch.py

Uses house_vision's nodes with config/house_vision_tuned.yaml from this package; don't also
run house_vision's vision.launch.py (two camera nodes would fight over the device).
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    share = os.path.join(get_package_share_directory('semantic_map'), 'config')
    tuned, cfg = (os.path.join(share, f) for f in ('house_vision_tuned.yaml', 'semantic_map.yaml'))
    return LaunchDescription([
        Node(package='house_vision', executable='camera_node', name='camera', output='screen',
             parameters=[tuned]),
        Node(package='house_vision', executable='house_detector_node', name='house_detector',
             output='screen', parameters=[tuned]),
        Node(package='semantic_map', executable='semantic_mapper', name='semantic_mapper',
             output='screen', parameters=[cfg]),
    ])
