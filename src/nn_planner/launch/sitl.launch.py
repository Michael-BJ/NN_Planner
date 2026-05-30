#!/usr/bin/env python3
"""
sitl.launch.py
==============
Menjalankan PX4 SITL + Gazebo server + Gazebo GUI saja.
Camera, VFH, MAVROS, dan misi dijalankan di terminal terpisah.

Usage:
    ros2 launch drone sitl.launch.py
    ros2 launch drone sitl.launch.py headless:=true
    ros2 launch drone sitl.launch.py vehicle:=x500_depth world:=obstacles
"""

import os
import subprocess

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, TimerAction
from launch.substitutions import LaunchConfiguration


def _kill_existing():
    for pattern in ["gz sim", "px4", "gzserver", "gzclient"]:
        try:
            subprocess.run(["pkill", "-f", pattern], capture_output=True)
        except Exception:
            pass
    import time; time.sleep(2.0)


_PX4_DIR = os.path.expanduser("~/PX4-Autopilot")
_PX4_BIN = os.path.join(_PX4_DIR, "build/px4_sitl_default/bin/px4")
_PX4_CWD = os.path.join(
    _PX4_DIR, "build/px4_sitl_default/src/modules/simulation/gz_bridge"
)


def _launch_px4_gz(context, vehicle_arg, headless_arg, world_arg):
    _kill_existing()

    vehicle  = vehicle_arg.perform(context)
    headless = headless_arg.perform(context).lower() == "true"
    world    = world_arg.perform(context)

    sim_model = vehicle if vehicle.startswith("gz_") else "gz_" + vehicle

    px4_env = {
        **os.environ,
        "GZ_CONFIG_PATH": "/usr/share/gz",
        "PX4_SIM_MODEL":  sim_model,
        "PX4_GZ_WORLD":   world,
        "HEADLESS":       "1",
    }

    gz_env = {
        **os.environ,
        "GZ_CONFIG_PATH": "/usr/share/gz",
    }

    actions = [
        ExecuteProcess(
            cmd=[_PX4_BIN],
            cwd=_PX4_CWD,
            name="px4_sitl",
            output="screen",
            env=px4_env,
        ),
    ]

    if not headless:
        # Delay 12 detik agar Gazebo server selesai load world
        actions.append(
            TimerAction(
                period=12.0,
                actions=[
                    ExecuteProcess(
                        cmd=["gz", "sim", "-g"],
                        name="gazebo_gui",
                        output="screen",
                        env=gz_env,
                    ),
                ],
            )
        )

    return actions


def generate_launch_description():

    arg_vehicle = DeclareLaunchArgument(
        "vehicle", default_value="x500_depth",
        description="Model drone: x500, x500_depth, x500_windy, dll",
    )
    arg_headless = DeclareLaunchArgument(
        "headless", default_value="false",
        description="true = jalankan tanpa jendela Gazebo GUI",
    )
    arg_world = DeclareLaunchArgument(
        "world", default_value="default",
        description="Nama world Gazebo tanpa ekstensi .sdf. Contoh: default, obstacles",
    )

    return LaunchDescription([
        arg_vehicle,
        arg_headless,
        arg_world,
        OpaqueFunction(
            function=_launch_px4_gz,
            args=[
                LaunchConfiguration("vehicle"),
                LaunchConfiguration("headless"),
                LaunchConfiguration("world"),
            ],
        ),
    ])
