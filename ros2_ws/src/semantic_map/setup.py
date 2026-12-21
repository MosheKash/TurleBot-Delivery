from glob import glob
from setuptools import setup

name = 'semantic_map'
setup(
    name=name, version='0.1.0', packages=[name],
    data_files=[('share/ament_index/resource_index/packages', ['resource/' + name]),
                ('share/' + name, ['package.xml']),
                ('share/' + name + '/launch', glob('launch/*.py')),
                ('share/' + name + '/config', glob('config/*.yaml'))],
    install_requires=['setuptools'], zip_safe=True,
    maintainer='ENEE408I Group 2', maintainer_email='noreply@example.com',
    description='Camera labels on the SLAM map', license='MIT',
    entry_points={'console_scripts': ['semantic_mapper = semantic_map.semantic_mapper:main']})
