#!/usr/bin/env python3
"""
octomap.launch.py
=================
Pipeline OctoMap dari depth camera untuk visualisasi 3D environment di RViz2.
Map akan terupdate secara realtime saat drone bergerak.

Stack yang dijalankan:
  1. mavros_tf_broadcaster  — /mavros/local_position/pose → TF odom→base_link
  2. static_tf_camera       — TF static: base_link → camera_depth_frame
  3. depth_to_pointcloud    — depth image (32FC1) → PointCloud2
  4. octomap_server         — PointCloud2 → OctoMap 3D (update inkremental)
  5. rviz2                  — visualisasi OctoMap + pointcloud

Prasyarat (jalankan terlebih dahulu di terminal terpisah):
  Terminal 1: ros2 launch nn_planner sitl.launch.py
  Terminal 2: ros2 launch nn_planner mavros_only.launch.py
  Terminal 3: ros2 launch nn_planner camera_vfh.launch.py

Kemudian jalankan launch ini:
  ros2 launch nn_planner octomap.launch.py
  ros2 launch nn_planner octomap.launch.py resolution:=0.05
  ros2 launch nn_planner octomap.launch.py resolution:=0.1 max_range:=5.0
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():

    arg_resolution = DeclareLaunchArgument(
        "resolution", default_value="0.1",
        description="Resolusi voxel OctoMap dalam meter (0.05=5cm, 0.1=10cm)",
    )
    arg_max_range = DeclareLaunchArgument(
        "max_range", default_value="4.0",
        description="Jangkauan maksimum depth camera yang dipakai OctoMap (meter)",
    )
    arg_min_range = DeclareLaunchArgument(
        "min_range", default_value="0.15",
        description="Jangkauan minimum depth camera (meter)",
    )

    resolution = LaunchConfiguration("resolution")
    max_range  = LaunchConfiguration("max_range")
    min_range  = LaunchConfiguration("min_range")

    # ── 1. TF Broadcaster: odom → base_link dari MAVROS pose ─────────────────
    tf_broadcaster = Node(
        package="nn_planner",
        executable="mavros_tf_broadcaster_node",
        name="mavros_tf_broadcaster",
        output="screen",
    )

    # ── 2. Static TF: base_link → camera_depth_frame ─────────────────────────
    # Kamera dipasang di depan drone, offset (10cm ke depan, 5cm ke bawah).
    # RPY = (-pi/2, 0, -pi/2) mengkonversi dari body ENU ke optical frame kamera
    # (z-forward, x-right, y-down sesuai konvensi ROS depth camera).
    static_tf_camera = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="base_link_to_camera_depth_frame",
        arguments=[
            "--x",     "0.10",
            "--y",     "0.00",
            "--z",     "-0.05",
            "--roll",  "-1.5708",
            "--pitch", "0.0",
            "--yaw",   "-1.5708",
            "--frame-id",       "base_link",
            "--child-frame-id", "camera_depth_frame",
        ],
        output="screen",
    )

    # ── 3. Depth Image → PointCloud2 ─────────────────────────────────────────
    depth_to_cloud = Node(
        package="nn_planner",
        executable="depth_to_pointcloud_node",
        name="depth_to_pointcloud",
        output="screen",
        parameters=[{
            "min_range":   min_range,
            "max_range":   max_range,
            "skip_pixels": 2,   # ambil 1 pixel per 2x2 blok → ~25% titik
        }],
    )

    # ── 4. OctoMap Server ────────────────────────────────────────────────────
    # Menerima PointCloud2 dalam frame camera_depth_frame, lalu mentransformasi
    # ke frame "odom" menggunakan TF2, dan membangun OctoMap inkremental.
    octomap_server = Node(
        package="octomap_server",
        executable="octomap_server_node",
        name="octomap_server",
        output="screen",
        parameters=[{
            "resolution":              resolution,
            "frame_id":               "odom",
            "sensor_model/max_range":  max_range,
            "latch":                  False,
            "filter_ground":          False,  # tidak ada ground plane di udara
        }],
        remappings=[
            ("cloud_in", "/realsense/depth/points"),
        ],
    )

    # ── 5. RViz2 ─────────────────────────────────────────────────────────────
    pkg_share  = get_package_share_directory("nn_planner")
    rviz_cfg   = os.path.join(pkg_share, "config", "drone_octomap.rviz")

    rviz2 = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        arguments=["-d", rviz_cfg],
        output="screen",
    )

    return LaunchDescription([
        arg_resolution,
        arg_max_range,
        arg_min_range,
        tf_broadcaster,
        static_tf_camera,
        depth_to_cloud,
        octomap_server,
        rviz2,
    ])
