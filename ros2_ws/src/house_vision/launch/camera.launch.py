"""Pi side: USB camera -> /camera/image/compressed."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    config = os.path.join(get_package_share_directory('house_vision'),
                          'config', 'house_vision.yaml')
    return LaunchDescription([
        Node(
            package='house_vision',
            executable='camera_node',
            name='camera',
            output='screen',
            parameters=[config],
        ),
    ])
