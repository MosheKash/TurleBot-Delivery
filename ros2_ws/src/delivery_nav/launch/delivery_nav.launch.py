"""ros2 launch delivery_nav delivery_nav.launch.py enabled:=true
Replaces arena_nav's explore_node (only one node may drive). enabled defaults to false."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory('delivery_nav'), 'config', 'delivery_nav.yaml')
    enabled = ParameterValue(LaunchConfiguration('enabled'), value_type=bool)
    return LaunchDescription([
        DeclareLaunchArgument('enabled', default_value='false',
                              description='true lets the robot drive (after a Start press)'),
        Node(package='delivery_nav', executable='mission_node', name='mission', output='screen',
             parameters=[cfg, {'enabled': enabled}])])
