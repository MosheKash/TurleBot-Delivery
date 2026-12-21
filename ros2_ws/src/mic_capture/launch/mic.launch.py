from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    device = LaunchConfiguration('device')
    return LaunchDescription([
        DeclareLaunchArgument('device', default_value='hw:CARD=Device,DEV=0',
                              description='ALSA capture device (see arecord -L)'),
        Node(
            package='mic_capture',
            executable='mic_publisher',
            parameters=[{'device': device}],
            output='screen',
        ),
    ])
