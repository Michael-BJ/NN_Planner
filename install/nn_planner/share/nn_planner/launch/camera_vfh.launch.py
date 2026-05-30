#!/usr/bin/env python3
"""
camera_vfh.launch.py
====================
Menjalankan pipeline depth camera + VFH obstacle avoidance (klasik).
Jalankan setelah sitl.launch.py sudah berjalan (~18 detik).

Node yang dijalankan:
    gz_depth_image_bridge  — bridge /depth_camera Gazebo → ROS2 (32FC1, meter)
    gz_depth_bridge_node   — konversi → /realsense/depth/* pipeline
    gz_depth_viewer_node   — colorized depth ke /depth_viz/image & /depth_viz/debug
    vfh_obstacle_avoidance — hitung arah aman, publish /vfh/movement_direction

Usage:
    ros2 launch drone camera_vfh.launch.py
"""

from launch import LaunchDescription
from launch.actions import ExecuteProcess, TimerAction
from launch_ros.actions import Node


def generate_launch_description():

    # ── rqt_image_view ───────────────────────────────────────────────────────
    image_viewer = TimerAction(
        period=6.0,
        actions=[
            ExecuteProcess(
                cmd=["ros2", "run", "rqt_image_view", "rqt_image_view",
                     "/vfh/visual"],
                name="rqt_image_view",
                output="screen",
            ),
        ],
    )

    # ── Bridge: Gazebo /depth_camera → ROS2 (32FC1, meter) ──────────────────
    gz_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        name="gz_depth_image_bridge",
        arguments=[
            "/depth_camera@sensor_msgs/msg/Image[gz.msgs.Image",
        ],
        output="screen",
    )

    # ── Konversi → /realsense/depth/* (D455-compatible) ──────────────────────
    depth_bridge = Node(
        package="nn_planner",
        executable="gz_depth_bridge_node",
        name="gz_depth_bridge_node",
        output="screen",
    )

    # ── Colorized depth viewer ────────────────────────────────────────────────
    depth_viewer = Node(
        package="nn_planner",
        executable="gz_depth_viewer_node",
        name="gz_depth_viewer_node",
        output="screen",
    )

    # ── VFH obstacle avoidance (klasik) ──────────────────────────────────────
    vfh_node = Node(
        package="nn_planner",
        executable="vfh_obstacle_avoidance_node",
        name="vfh_obstacle_avoidance",
        output="screen",
        parameters=[{
            "hfov_deg":          88.0,   # Intel RealSense D455 HFOV
            "d_min":            300.0,   # 0.3m minimum valid depth (mm)
            "d_max":           4000.0,   # 4m efektif
            "threshold":         0.45,   # single threshold VFH klasik
            "smooth_window":        2,
            "min_valley_width":     3,   # 3 sektor = 30 derajat lebar minimum valley
            "robot_radius":      346.0,  # mm — setengah diagonal drone 49x49cm
            "safety_dist":       500.0,  # mm — buffer keamanan
            "show_debug":        False,
            "publish_visual":     True,
        }],
    )

    return LaunchDescription([
        gz_bridge,
        depth_bridge,
        depth_viewer,
        vfh_node,
        image_viewer,
    ])