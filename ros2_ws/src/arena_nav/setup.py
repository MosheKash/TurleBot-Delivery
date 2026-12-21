from glob import glob
from setuptools import setup

setup(
    name='arena_nav', version='0.1.0', packages=['arena_nav'],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/arena_nav']),
        ('share/arena_nav', ['package.xml']),
    ],
    install_requires=['setuptools'], zip_safe=True,
    entry_points={'console_scripts': ['explore_node = arena_nav.explore_node:main']},
)
