"""Camera + house detector.

    ros2 launch house_vision vision.launch.py                  # both, on the Pi
    ros2 launch house_vision vision.launch.py camera:=false    # detector only (e.g. Jetson)
    ros2 launch house_vision vision.launch.py detector:=false  # camera only
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    config = os.path.join(get_package_share_directory('house_vision'),
                          'config', 'house_vision.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('camera', default_value='true', description='start camera_node'),
        DeclareLaunchArgument('detector', default_value='true',
                              description='start house_detector'),
        Node(
            package='house_vision',
            executable='camera_node',
            name='camera',
            output='screen',
            parameters=[config],
            condition=IfCondition(LaunchConfiguration('camera')),
        ),
        Node(
            package='house_vision',
            executable='house_detector_node',
            name='house_detector',
            output='screen',
            parameters=[config],
            condition=IfCondition(LaunchConfiguration('detector')),
        ),
    ])
