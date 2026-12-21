"""TurtleBot3 bringup + slam_toolbox (online async) on the Pi.

    ros2 launch slam_tools slam.launch.py                 # bringup + SLAM
    ros2 launch slam_tools slam.launch.py auto:=true      # also freeze the map once the arena is mapped
    ros2 launch slam_tools slam.launch.py bringup:=false  # SLAM only (bringup already running)
    ros2 launch slam_tools slam.launch.py slam_params_file:=/path/to.yaml
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    share = get_package_share_directory('slam_tools')
    tb3 = get_package_share_directory('turtlebot3_bringup')
    return LaunchDescription([
        DeclareLaunchArgument('bringup', default_value='true',
                              description='also start turtlebot3_bringup robot.launch.py'),
        DeclareLaunchArgument('beams', default_value='1440',
                              description='scan_normalizer bins per revolution (1440 = 0.25 deg)'),
        DeclareLaunchArgument('auto', default_value='false',
                              description='run map_supervisor (its timeout starts at launch)'),
        DeclareLaunchArgument('slam_params_file',
                              default_value=os.path.join(share, 'config', 'slam_pi.yaml')),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(tb3, 'launch', 'robot.launch.py')),
            condition=IfCondition(LaunchConfiguration('bringup'))),
        # LDS-02 beam count varies per revolution; Karto needs a fixed count
        Node(package='slam_tools', executable='scan_normalizer', name='scan_normalizer',
             output='screen',
             parameters=[{'beams': ParameterValue(LaunchConfiguration('beams'), value_type=int)}]),
        Node(package='slam_toolbox', executable='async_slam_toolbox_node', name='slam_toolbox',
             output='screen',
             parameters=[LaunchConfiguration('slam_params_file'), {'use_sim_time': False}]),
        # owns map->odom: identity until /slam/frozen, then corrected against the frozen map
        Node(package='slam_tools', executable='scan_localizer', name='scan_localizer', output='screen'),
        Node(package='slam_tools', executable='map_supervisor', name='map_supervisor', output='screen',
             parameters=[{'timeout_s': 1200.0}],  # counts from launch; arena_nav has its own 420 s exploration limit
             condition=IfCondition(LaunchConfiguration('auto'))),
    ])
