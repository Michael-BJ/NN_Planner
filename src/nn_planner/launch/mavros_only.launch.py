#!/usr/bin/env python3
"""
mavros_only.launch.py
=====================
Menjalankan MAVROS + px4_sensor_reader saja.
Jalankan ini setelah sitl.launch.py sudah berjalan.

Misi dijalankan terpisah di terminal lain:
    ros2 launch nn_planner mission.launch.py          ← misi A→B
    ros2 launch nn_planner mission.launch.py mission:=takeoff_test

Usage:
    ros2 launch nn_planner mavros_only.launch.py
    ros2 launch nn_planner mavros_only.launch.py fcu_url:=/dev/ttyACM0:57600
"""

import os
import subprocess

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

_MAVROS_CFG = "/opt/ros/jazzy/share/mavros/launch/px4_config.yaml"
_LOCAL_PLG  = os.path.join(
    os.path.dirname(__file__), "px4_pluginlists.yaml"
)


def _kill_mavros(context):
    """Kill stale MAVROS dari sesi sebelumnya."""
    try:
        subprocess.run(["pkill", "-x", "mavros_node"], capture_output=True)
    except Exception:
        pass
    import time; time.sleep(1.5)
    return []


def generate_launch_description():

    arg_fcu_url = DeclareLaunchArgument(
        "fcu_url", default_value="udp://:14540@127.0.0.1:14580",
        description="MAVLink FCU URL — SITL: udp://:14540@127.0.0.1:14580 | USB: /dev/ttyACM0:57600",
    )

    fcu_url = LaunchConfiguration("fcu_url")

    # ── 0. Bersihkan proses MAVROS lama ──────────────────────────────────────
    kill_old = OpaqueFunction(function=_kill_mavros)

    # ── 1. MAVROS ─────────────────────────────────────────────────────────────
    mavros_node = Node(
        package="mavros",
        executable="mavros_node",
        name="mavros",
        namespace="mavros",
        output="screen",
        parameters=[
            {"fcu_url":             fcu_url},
            {"gcs_url":             ""},
            {"target_system_id":    1},
            {"target_component_id": 1},
            {"fcu_protocol":        "v2.0"},
            _MAVROS_CFG,
            _LOCAL_PLG,
        ],
    )

    # ── 2. PX4 Sensor Reader ──────────────────────────────────────────────────
    # Delay 6 detik agar MAVROS selesai connect ke PX4.
    sensor_reader = TimerAction(
        period=6.0,
        actions=[
            Node(
                package="nn_planner",
                executable="px4_sensor_reader",
                name="px4_sensor_reader",
                output="screen",
                parameters=[{"fcu_url": fcu_url}],
            ),
        ],
    )

    return LaunchDescription([
        arg_fcu_url,
        kill_old,
        mavros_node,
        sensor_reader,
    ])
