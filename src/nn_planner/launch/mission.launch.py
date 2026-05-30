#!/usr/bin/env python3
"""
mission.launch.py
=================
Menjalankan misi terbang secara mandiri.
Pastikan sitl.launch.py dan mavros_only.launch.py sudah berjalan.

Usage:
    # Misi A→B dengan obstacle avoidance (default)
    ros2 launch nn_planner mission.launch.py

    # Ganti parameter misi A→B
    ros2 launch nn_planner mission.launch.py goal_x:=15.0 forward_speed:=0.5

    # Misi takeoff & landing test saja
    ros2 launch nn_planner mission.launch.py mission:=takeoff_test

Parameter:
    mission        : jenis misi — 'ab' (default) atau 'takeoff_test'
    goal_x         : jarak target B dalam meter East (default: 20.0)
    forward_speed  : kecepatan maju m/s              (default: 0.3)
    target_alt     : ketinggian terbang m             (default: 2.0)
    arrive_dist    : jarak dianggap tiba di B m       (default: 1.0)
    max_lateral    : batas penyimpangan lateral m     (default: 5.0)
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():

    # ── argumen ───────────────────────────────────────────────────────────────
    arg_mission = DeclareLaunchArgument(
        "mission", default_value="ab",
        description="Jenis misi: 'ab' = A→B obstacle avoidance | 'takeoff_test' = takeoff & land",
    )
    arg_goal_x = DeclareLaunchArgument(
        "goal_x", default_value="20.0",
        description="Jarak target B ke arah East (m)",
    )
    arg_speed = DeclareLaunchArgument(
        "forward_speed", default_value="0.3",
        description="Kecepatan maju drone (m/s)",
    )
    arg_alt = DeclareLaunchArgument(
        "target_alt", default_value="2.0",
        description="Ketinggian terbang (m)",
    )
    arg_arrive = DeclareLaunchArgument(
        "arrive_dist", default_value="1.0",
        description="Jarak dianggap tiba di B (m)",
    )
    arg_lateral = DeclareLaunchArgument(
        "max_lateral", default_value="5.0",
        description="Batas penyimpangan lateral maksimum (m)",
    )

    mission      = LaunchConfiguration("mission")
    goal_x       = LaunchConfiguration("goal_x")
    fwd_speed    = LaunchConfiguration("forward_speed")
    target_alt   = LaunchConfiguration("target_alt")
    arrive_dist  = LaunchConfiguration("arrive_dist")
    max_lateral  = LaunchConfiguration("max_lateral")

    # ── misi A→B ──────────────────────────────────────────────────────────────
    ab_mission_node = Node(
        package="nn_planner",
        executable="control_command",
        name="control_command",
        output="screen",
        condition=IfCondition(PythonExpression(["'", mission, "' == 'ab'"])),
        parameters=[{
            "target_alt":    target_alt,
            "goal_x":        goal_x,
            "forward_speed": fwd_speed,
            "arrive_dist":   arrive_dist,
            "max_lateral":   max_lateral,
        }],
    )

    # ── takeoff & land test ───────────────────────────────────────────────────
    takeoff_test_node = Node(
        package="nn_planner",
        executable="takeoff_land_test",
        name="takeoff_land_test",
        output="screen",
        condition=IfCondition(PythonExpression(["'", mission, "' == 'takeoff_test'"])),
        parameters=[{
            "target_alt": target_alt,
        }],
    )

    return LaunchDescription([
        arg_mission,
        arg_goal_x,
        arg_speed,
        arg_alt,
        arg_arrive,
        arg_lateral,
        ab_mission_node,
        takeoff_test_node,
    ])
