from glob import glob
from setuptools import setup

package_name = 'slam_tools'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
        ('share/' + package_name + '/scripts', glob('scripts/*.sh') + glob('scripts/*.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ENEE408I Group 2',
    maintainer_email='noreply@example.com',
    description='SLAM launch/benchmark/WASD drive tools for the TurtleBot3',
    license='MIT',
    entry_points={
        'console_scripts': [
            'wasd_drive = slam_tools.wasd_drive:main',
            'wasd_bridge = slam_tools.wasd_bridge:main',
            'slam_bench = slam_tools.slam_bench:main',
            'scan_normalizer = slam_tools.scan_normalizer:main',
            'scan_localizer = slam_tools.scan_localizer:main',
            'map_supervisor = slam_tools.map_supervisor:main',
        ],
    },
)
