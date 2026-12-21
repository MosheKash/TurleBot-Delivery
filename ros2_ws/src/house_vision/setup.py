from glob import glob

from setuptools import setup

package_name = 'house_vision'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ENEE408I Group 2',
    maintainer_email='noreply@example.com',
    description='Camera and colored-house detection for the delivery robot.',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'camera_node = house_vision.camera_node:main',
            'record_frames = house_vision.record_frames:main',
            'house_detector_node = house_vision.house_detector_node:main',
        ],
    },
)
