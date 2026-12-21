from glob import glob
from setuptools import setup

setup(
    name='delivery_nav', version='0.1.0', packages=['delivery_nav'],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/delivery_nav']),
        ('share/delivery_nav', ['package.xml']),
        ('share/delivery_nav/config', glob('config/*.yaml')),
        ('share/delivery_nav/launch', glob('launch/*.py')),
    ],
    install_requires=['setuptools'], zip_safe=True,
    entry_points={'console_scripts': ['mission_node = delivery_nav.mission_node:main']},
)
