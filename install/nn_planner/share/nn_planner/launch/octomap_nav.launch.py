#!/usr/bin/env python3
"""
octomap_nav.launch.py
=====================
Launch file lengkap untuk navigasi drone + OctoMap 3D visualization.

Menjalankan:
  1. ros_gz_bridge        — jembatan Gazebo → ROS2 depth image
  2. gz_depth_bridge_node — konversi + publikasi camera_info
  3. vfh_obstacle_avoidance_node — VFH obstacle avoidance
  4. grid_map_node        — 2D grid map untuk path planning
  5. dstar_planner_node   — D* Lite path planner
  6. octomap_node         — 3D voxel map + TF broadcaster (BARU)
  7. rviz2                — visualisasi 3D environment + navigasi

Usage:
    ros2 launch nn_planner octomap_nav.launch.py
    ros2 launch nn_planner octomap_nav.launch.py goal_x:=15.0 goal_y:=5.0
    ros2 launch nn_planner octomap_nav.launch.py voxel_size:=0.3 d_max:=6.0

Parameter OctoMap yang bisa diubah:
    voxel_size  — ukuran voxel (default: 0.20 m)
    d_max       — jarak maksimum depth camera (default: 4.0 m)
    depth_step  — stride pixel untuk downsampling (default: 4)
    z_max       — batas atas ketinggian yang dipetakan (default: 4.0 m)
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, ExecuteProcess, TimerAction,
)
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory("nn_planner")
    rviz_cfg  = os.path.join(pkg_share, "rviz", "octomap_nav.rviz")

    # ── Launch arguments: navigasi ───────────────────────────────────────────
    arg_goal_x = DeclareLaunchArgument(
        "goal_x", default_value="20.0",
        description="Target East dari posisi takeoff (m)")
    arg_goal_y = DeclareLaunchArgument(
        "goal_y", default_value="0.0",
        description="Target North dari posisi takeoff (m)")
    arg_alt = DeclareLaunchArgument(
        "target_alt", default_value="2.0",
        description="Ketinggian terbang (m)")
    arg_goal_mode = DeclareLaunchArgument(
        "goal_mode", default_value="fixed",
        description="'fixed' atau 'frontier'")
    arg_map_w = DeclareLaunchArgument(
        "map_width", default_value="50.0",
        description="Lebar 2D grid map (m)")
    arg_map_h = DeclareLaunchArgument(
        "map_height", default_value="30.0",
        description="Tinggi 2D grid map (m)")

    # ── Launch arguments: OctoMap ────────────────────────────────────────────
    arg_voxel = DeclareLaunchArgument(
        "voxel_size", default_value="0.20",
        description="Ukuran voxel OctoMap (m)")
    arg_d_max = DeclareLaunchArgument(
        "d_max", default_value="4.0",
        description="Jarak maksimum depth yang diproses (m)")
    arg_depth_step = DeclareLaunchArgument(
        "depth_step", default_value="4",
        description="Stride pixel depth image (1=full resolution)")
    arg_z_max = DeclareLaunchArgument(
        "z_max", default_value="4.0",
        description="Batas ketinggian maksimum yang dipetakan (m)")

    goal_x     = LaunchConfiguration("goal_x")
    goal_y     = LaunchConfiguration("goal_y")
    target_alt = LaunchConfiguration("target_alt")
    goal_mode  = LaunchConfiguration("goal_mode")
    map_width  = LaunchConfiguration("map_width")
    map_height = LaunchConfiguration("map_height")
    voxel_size = LaunchConfiguration("voxel_size")
    d_max      = LaunchConfiguration("d_max")
    depth_step = LaunchConfiguration("depth_step")
    z_max      = LaunchConfiguration("z_max")

    # ── Gazebo bridge: depth image ───────────────────────────────────────────
    gz_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        name="gz_depth_image_bridge",
        arguments=[
            "/depth_camera@sensor_msgs/msg/Image[gz.msgs.Image",
        ],
        output="screen",
    )

    # ── Depth bridge: Gazebo → RealSense format + camera_info ───────────────
    depth_bridge = Node(
        package="nn_planner",
        executable="gz_depth_bridge_node",
        name="gz_depth_bridge_node",
        output="screen",
    )

    # ── VFH obstacle avoidance ───────────────────────────────────────────────
    vfh_node = Node(
        package="nn_planner",
        executable="vfh_obstacle_avoidance_node",
        name="vfh_obstacle_avoidance",
        output="screen",
        parameters=[{
            "hfov_deg":        88.0,
            "d_min":          300.0,
            "d_max":         4000.0,
            "threshold":       0.45,
            "smooth_window":      2,
            "min_valley_width":   3,
            "robot_radius":    346.0,
            "safety_dist":     500.0,
            "show_debug":      False,
            "publish_visual":   True,
        }],
    )

    # ── 2D Grid map (delay 3s sampai depth bridge aktif) ────────────────────
    grid_map_node = TimerAction(period=3.0, actions=[
        Node(
            package="nn_planner",
            executable="grid_map_node",
            name="grid_map_node",
            output="screen",
            parameters=[{
                "cell_size":        0.2,
                "map_width":        map_width,
                "map_height":       map_height,
                "hfov_deg":        88.0,
                "vfov_deg":        58.0,
                "d_min":            0.3,
                "d_max":            4.0,
                "z_band":           1.5,
                "hit_inc":          0.12,
                "decay_rate":       0.995,
                "occ_threshold":    0.50,
                "frontier_min_size": 3,
            }],
        ),
    ])

    # ── D* Lite planner (delay 5s) ───────────────────────────────────────────
    dstar_node = TimerAction(period=5.0, actions=[
        Node(
            package="nn_planner",
            executable="dstar_planner_node",
            name="dstar_planner_node",
            output="screen",
            parameters=[{
                "goal_x":           goal_x,
                "goal_y":           goal_y,
                "target_alt":       target_alt,
                "waypoint_spacing": 1.0,
                "replan_threshold": 3,
                "goal_mode":        goal_mode,
            }],
        ),
    ])

    # ── OctoMap 3D node (delay 2s) ───────────────────────────────────────────
    octomap_node = TimerAction(period=2.0, actions=[
        Node(
            package="nn_planner",
            executable="octomap_node",
            name="octomap_node",
            output="screen",
            parameters=[{
                "voxel_size":   voxel_size,
                "d_min":        0.3,
                "d_max":        d_max,
                "depth_step":   depth_step,
                "z_min":       -0.5,
                "z_max":        z_max,
                "max_voxels":   200000,
                "pub_rate_hz":  2.0,
                "cam_x_offset": 0.10,
                "cam_z_offset": 0.02,
            }],
        ),
    ])

    # ── RViz2 visualisasi (delay 6s sampai semua node aktif) ────────────────
    rviz_node = TimerAction(period=6.0, actions=[
        Node(
            package="rviz2",
            executable="rviz2",
            name="rviz2",
            output="screen",
            arguments=["-d", rviz_cfg] if os.path.exists(rviz_cfg) else [],
        ),
    ])

    return LaunchDescription([
        # Arguments navigasi
        arg_goal_x, arg_goal_y, arg_alt, arg_goal_mode, arg_map_w, arg_map_h,
        # Arguments octomap
        arg_voxel, arg_d_max, arg_depth_step, arg_z_max,
        # Nodes
        gz_bridge,
        depth_bridge,
        vfh_node,
        grid_map_node,
        dstar_node,
        octomap_node,
        rviz_node,
    ])
