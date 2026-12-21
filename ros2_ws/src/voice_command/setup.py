from glob import glob

from setuptools import setup

package_name = 'voice_command'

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
    description='Voice commands for the delivery robot: speech -> LLM parser -> confirmed order.',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'voice_command_node = voice_command.voice_command_node:main',
            'order_manager_node = voice_command.order_manager_node:main',
            'speech_node = voice_command.speech_node:main',
        ],
    },
)
