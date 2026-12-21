import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    config = os.path.join(get_package_share_directory('voice_command'),
                          'config', 'voice_command.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('recognizer', default_value='vosk',
                              description='vosk, whisper or none'),
        Node(
            package='voice_command',
            executable='voice_command_node',
            name='voice_command',
            output='screen',
            parameters=[config, {'recognizer': LaunchConfiguration('recognizer')}],
        ),
    ])
