"""Semantic mapper only. Start SLAM and house_vision (vision.launch.py) separately."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory('semantic_map'), 'config', 'semantic_map.yaml')
    return LaunchDescription([Node(package='semantic_map', executable='semantic_mapper',
                                   name='semantic_mapper', output='screen', parameters=[cfg])])
