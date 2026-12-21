"""Pi side: /voice/command -> confirmed /delivery_order and /mission/control, and the
speaker (/speech/say read out loud).

    ros2 launch voice_command order_manager.launch.py                 # both
    ros2 launch voice_command order_manager.launch.py speech:=false   # no speech_node
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    config = os.path.join(get_package_share_directory('voice_command'),
                          'config', 'voice_command.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('speech', default_value='true', description='start speech_node'),
        Node(
            package='voice_command',
            executable='order_manager_node',
            name='order_manager',
            output='screen',
            parameters=[config],
        ),
        Node(
            package='voice_command',
            executable='speech_node',
            name='speech',
            output='screen',
            parameters=[config],
            condition=IfCondition(LaunchConfiguration('speech')),
        ),
    ])
