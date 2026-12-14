"""Install the Python library and ROS 2 entry point."""

from setuptools import setup


# Register Python modules and the installed ROS package resources.
name = 'rrt_planner'
setup(
    name=name,
    version='0.1.0',
    packages=[name],
    # Keep launch and configuration files under the package share directory.
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + name]),
        ('share/' + name, ['package.xml']),
        ('share/' + name + '/launch', ['launch/rrt_planner.launch.py']),
        ('share/' + name + '/config', ['config/rrt_planner.yaml']),
    ],
    python_requires='>=3.10',
    install_requires=['numpy', 'setuptools'],
    tests_require=['pytest'],
    license='MIT',
    zip_safe=False,
    entry_points={'console_scripts': ['rrt_planner = rrt_planner.node:main']},
)
