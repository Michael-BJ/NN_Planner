from setuptools import find_packages, setup

package_name = 'nn_planner'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', [
            'launch/sitl.launch.py',
            'launch/mavros_only.launch.py',
            'launch/camera_vfh.launch.py',
            'launch/mission.launch.py',
            'launch/octomap.launch.py',
            'launch/octomap_nav.launch.py',
            'launch/px4_pluginlists.yaml',
        ]),
        ('share/' + package_name + '/config', [
            'config/drone_octomap.rviz',
        ]),
        ('share/' + package_name + '/rviz', [
            'rviz/octomap_nav.rviz',
        ]),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='michael',
    maintainer_email='michaelbryanjahanto@gmail.com',
    description='Drone obstacle avoidance with VFH, RealSense D455, and PX4/MAVROS',
    license='TODO: License declaration',
    extras_require={'test': ['pytest']},
    entry_points={
        'console_scripts': [
            'px4_sensor_reader = nn_planner.px4_sensor_reader:main',
            'realsense_d455_node = nn_planner.realsense_d455_node:main',
            'vfh_obstacle_avoidance_node = nn_planner.vfh_realsense:main',
            'control_command = nn_planner.control_command:main',
            'takeoff_land_test = nn_planner.takeoff_land_test:main',
            'motor_test = nn_planner.motor_test:main',
            'gz_depth_bridge_node = nn_planner.gz_depth_bridge_node:main',
            'gz_depth_viewer_node = nn_planner.gz_depth_viewer_node:main',
            'depth_to_pointcloud_node = nn_planner.depth_to_pointcloud_node:main',
            'mavros_tf_broadcaster_node = nn_planner.mavros_tf_broadcaster_node:main',
            'grid_map_node = nn_planner.grid_map_node:main',
            'dstar_planner_node = nn_planner.dstar_planner_node:main',
            'ab_mission_node = nn_planner.ab_mission_node:main',
            'octomap_node = nn_planner.octomap_node:main',
        ],
    },
)
