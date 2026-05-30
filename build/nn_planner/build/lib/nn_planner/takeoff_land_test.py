#!/usr/bin/env python3
"""
takeoff_land_test.py
====================
Takeoff & landing test node for PX4 via MAVROS — OFFBOARD mode.
Uses position setpoints (PoseStamped) for stable SITL operation,
avoiding AUTO.TAKEOFF which relies on EKF yaw from magnetometer.

Flow:
  1. Wait for px4_sensor_reader connection (/px4/state)
  2. Pre-stream setpoints (required before OFFBOARD activates)
  3. ARM drone
  4. Switch to OFFBOARD
  5. Climb to target altitude using position setpoints
  6. Hover for N seconds
  7. Descend slowly to ground
  8. DISARM

Usage:
    ros2 run drone takeoff_land_test
    ros2 run drone takeoff_land_test --ros-args -p target_alt:=3.0 -p hover_time:=10.0

Parameters:
    target_alt      : target altitude in meters (default: 2.0)
    hover_time      : hover duration in seconds (default: 8.0)
    setpoint_rate   : setpoint publish frequency in Hz (default: 20.0)
    arm_timeout     : ARM timeout in seconds (default: 30.0)
    connect_timeout : MAVROS connection timeout in seconds (default: 30.0)
    land_speed      : descent speed in m/s (default: 0.5)
    xy_hold         : hold current XY position (True) or origin (0,0) (default: True)

OFFBOARD PX4 Notes:
  - Setpoints MUST be streamed BEFORE switching to OFFBOARD mode
  - Minimum frequency 2 Hz, recommended 20 Hz
  - If setpoints stop for > 500ms, PX4 will fallback to HOLD/LOITER
  - Coordinates: mavros/setpoint_position/local uses ENU frame → z positive = up
"""

import json
import math
import threading
import time

import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

from geometry_msgs.msg import PoseStamped
from mavros_msgs.srv import CommandBool, SetMode
from std_msgs.msg import String


class TakeoffLandNode(Node):

    def __init__(self):
        super().__init__("takeoff_land_test")

        # ── parameters ──────────────────────────────────────────────────────
        self.declare_parameter("target_alt",      2.0)
        self.declare_parameter("hover_time",      8.0)
        self.declare_parameter("setpoint_rate",  20.0)
        self.declare_parameter("arm_timeout",    30.0)
        self.declare_parameter("connect_timeout",30.0)
        self.declare_parameter("land_speed",      0.5)   # descent speed m/s
        self.declare_parameter("xy_hold",        True)   # hold current XY position
        self.declare_parameter("move_dist",       2.0)    # movement distance forward/back/left/right (m)
        self.declare_parameter("move_speed",      0.5)    # movement speed m/s
        self.declare_parameter("move_pause",      2.0)    # pause between movements (s)

        self._target_alt      = float(self.get_parameter("target_alt").value)
        self._hover_time      = float(self.get_parameter("hover_time").value)
        self._setpoint_rate   = float(self.get_parameter("setpoint_rate").value)
        self._arm_timeout     = float(self.get_parameter("arm_timeout").value)
        self._connect_timeout = float(self.get_parameter("connect_timeout").value)
        self._land_speed      = float(self.get_parameter("land_speed").value)
        self._xy_hold         = bool(self.get_parameter("xy_hold").value)
        self._move_dist       = float(self.get_parameter("move_dist").value)
        self._move_speed      = float(self.get_parameter("move_speed").value)
        self._move_pause      = float(self.get_parameter("move_pause").value)

        # ── state from px4_sensor_reader ────────────────────────────────────
        self._connected  = False
        self._armed      = False
        self._mode       = ""
        self._local_x    = 0.0
        self._local_y    = 0.0
        self._local_z    = 0.0

        # ── active setpoint (updated by sequence thread) ────────────────────
        self._sp_x = 0.0
        self._sp_y = 0.0
        self._sp_z = 0.0
        self._sp_lock = threading.Lock()

        # ── subscribers to px4_sensor_reader ───────────────────────────────
        self.create_subscription(String, "/px4/state",   self._cb_state,   10)
        self.create_subscription(String, "/px4/sensors", self._cb_sensors, 10)

        # ── position setpoint publisher ─────────────────────────────────────
        self._pub_sp = self.create_publisher(
            PoseStamped, "/mavros/setpoint_position/local", 10
        )

        # ── service clients ─────────────────────────────────────────────────
        self._arming_client = self.create_client(CommandBool, "/mavros/cmd/arming")
        self._mode_client   = self.create_client(SetMode,     "/mavros/set_mode")

        # ── setpoint publish timer (runs continuously) ──────────────────────
        period = 1.0 / self._setpoint_rate
        self._sp_timer = self.create_timer(period, self._publish_setpoint)

        self._log_header()

    def _log_header(self):
        self.get_logger().info("=" * 60)
        self.get_logger().info("  PX4 Takeoff & Landing Test — OFFBOARD Mode")
        self.get_logger().info("=" * 60)
        self.get_logger().info(f"  Target altitude  : {self._target_alt} m")
        self.get_logger().info(f"  Hover time       : {self._hover_time} s")
        self.get_logger().info(f"  Setpoint rate    : {self._setpoint_rate} Hz")
        self.get_logger().info(f"  Land speed       : {self._land_speed} m/s")
        self.get_logger().info(f"  XY hold          : {self._xy_hold}")
        self.get_logger().info(f"  Move distance    : {self._move_dist} m")
        self.get_logger().info(f"  Move speed       : {self._move_speed} m/s")
        self.get_logger().info("-" * 60)
        self.get_logger().info("  Mode: OFFBOARD + setpoint_position/local (ENU)")
        self.get_logger().info("  Independent of magnetometer/EKF yaw ✓")
        self.get_logger().info("=" * 60)

    # ── callbacks ────────────────────────────────────────────────────────────

    def _cb_state(self, msg: String):
        try:
            d = json.loads(msg.data)
            prev = self._connected
            self._connected = d.get("connected", False)
            self._armed     = d.get("armed", False)
            self._mode      = d.get("mode", "")
            if not prev and self._connected:
                self.get_logger().info("[STATE] MAVROS CONNECTED ✓")
        except Exception:
            pass

    def _cb_sensors(self, msg: String):
        try:
            d = json.loads(msg.data)
            # px4_sensor_reader publishes local_x/y/z in get_sensor_snapshot()
            if "local_x" in d:
                self._local_x = d["local_x"]
            if "local_y" in d:
                self._local_y = d["local_y"]
            if "local_z" in d:
                self._local_z = d["local_z"]
        except Exception:
            pass

    # ── setpoint publisher (timer callback, thread-safe) ────────────────────

    def _publish_setpoint(self):
        msg = PoseStamped()
        msg.header.stamp    = self.get_clock().now().to_msg()
        msg.header.frame_id = "map"
        with self._sp_lock:
            msg.pose.position.x = self._sp_x
            msg.pose.position.y = self._sp_y
            msg.pose.position.z = self._sp_z
        # Orientation: yaw = 0 (facing east in ENU)
        msg.pose.orientation.w = 1.0
        self._pub_sp.publish(msg)

    def _set_sp(self, x: float, y: float, z: float):
        """Update the active setpoint; continuously published by the timer."""
        with self._sp_lock:
            self._sp_x = x
            self._sp_y = y
            self._sp_z = z

    # ── service helpers ──────────────────────────────────────────────────────

    def _call(self, client, request, timeout: float = 8.0):
        future = client.call_async(request)
        deadline = time.time() + timeout
        while not future.done():
            if time.time() > deadline:
                return None
            time.sleep(0.05)
        return future.result()

    def _set_mode(self, mode: str) -> bool:
        if not self._mode_client.wait_for_service(timeout_sec=5.0):
            self.get_logger().error(f"[MODE] Service not available")
            return False
        req = SetMode.Request()
        req.custom_mode = mode
        res = self._call(self._mode_client, req)
        if res and res.mode_sent:
            self.get_logger().info(f"[MODE] → {mode} ✓")
            return True
        self.get_logger().error(f"[MODE] Failed to set {mode}")
        return False

    def _arm(self, value: bool) -> bool:
        if not self._arming_client.wait_for_service(timeout_sec=5.0):
            self.get_logger().error("[ARM] Service not available")
            return False
        req = CommandBool.Request()
        req.value = value
        res = self._call(self._arming_client, req)
        if res and res.success:
            self.get_logger().info(f"[ARM] {'ARMED' if value else 'DISARMED'} ✓")
            return True
        code = res.result if res else -1
        self.get_logger().warn(f"[ARM] Rejected by PX4 (result={code})")
        return False

    # ── wait helpers ────────────────────────────────────────────────────────

    def _wait_altitude(self, target_z: float, tolerance: float = 0.15,
                       stable_secs: float = 1.5, timeout: float = 60.0) -> bool:
        """Wait until drone reaches target_z ± tolerance and remains stable for stable_secs."""
        stable_since = None
        t0 = time.time()
        while time.time() - t0 < timeout:
            err = abs(self._local_z - target_z)
            if err <= tolerance:
                if stable_since is None:
                    stable_since = time.time()
                secs = time.time() - stable_since
                self.get_logger().info(
                    f"[ALT] z={self._local_z:.2f}m / target={target_z:.2f}m "
                    f"err={err:.2f}m stable {secs:.1f}/{stable_secs:.1f}s",
                    throttle_duration_sec=0.5,
                )
                if secs >= stable_secs:
                    return True
            else:
                stable_since = None
                self.get_logger().info(
                    f"[ALT] z={self._local_z:.2f}m / target={target_z:.2f}m "
                    f"err={err:.2f}m | mode={self._mode}",
                    throttle_duration_sec=1.0,
                )
            time.sleep(0.1)
        self.get_logger().warn(
            f"[ALT] Timeout {timeout:.0f}s — z={self._local_z:.2f}m / target={target_z:.2f}m"
        )
        return False

    # ── landing via setpoint ─────────────────────────────────────────────────

    def _descend_to_ground(self, hold_x: float, hold_y: float, ground_z: float) -> None:
        """
        Slowly descend to ground_z (CoM position when drone is on ground).
        X500 CoM offset ~1.4m from ground; ground_z measured at startup.
        """
        step_interval = 0.2  # detik antar step
        step_size = self._land_speed * step_interval  # meter per step

        current_z = self._local_z
        self.get_logger().info(
            f"[LAND] Descending from z={current_z:.2f}m "
            f"-> ground_z={ground_z:.2f}m (x500 CoM offset), speed={self._land_speed} m/s"
        )

        target_land_z = ground_z + 0.05  # small buffer to avoid pushing into ground

        while current_z > target_land_z:
            current_z = max(target_land_z, current_z - step_size)
            self._set_sp(hold_x, hold_y, current_z)
            self.get_logger().info(
                f"[LAND] Setpoint z={current_z:.2f}m | Actual z={self._local_z:.2f}m",
                throttle_duration_sec=0.5,
            )
            time.sleep(step_interval)

        # Final: set exactly at ground_z
        self._set_sp(hold_x, hold_y, ground_z)
        time.sleep(1.5)


    def _move_to(self, target_x: float, target_y: float, target_z: float,
                 label: str = "", timeout: float = 20.0) -> bool:
        """
        Move drone to (target_x, target_y, target_z) by incrementally
        advancing the setpoint at move_speed.
        Returns True if position is reached within timeout.
        """
        step_interval = 0.1  # 10Hz setpoint update rate
        step_size = self._move_speed * step_interval  # meter per step

        # Starting position
        start_x = self._sp_x
        start_y = self._sp_y
        start_z = self._sp_z

        dx = target_x - start_x
        dy = target_y - start_y
        dz = target_z - start_z
        total_dist = (dx**2 + dy**2 + dz**2) ** 0.5

        if total_dist < 0.01:
            return True

        self.get_logger().info(
            f"[MOVE] {label} → ({target_x:.2f}, {target_y:.2f}, {target_z:.2f})m "
            f"dist={total_dist:.2f}m speed={self._move_speed}m/s"
        )

        steps = max(1, int(total_dist / step_size))
        t0 = time.time()

        for i in range(1, steps + 1):
            if time.time() - t0 > timeout:
                self.get_logger().warn(f"[MOVE] {label} timeout after {timeout:.0f}s")
                return False
            ratio = i / steps
            cx = start_x + dx * ratio
            cy = start_y + dy * ratio
            cz = start_z + dz * ratio
            self._set_sp(cx, cy, cz)
            self.get_logger().info(
                f"  [{label}] setpoint=({cx:.2f},{cy:.2f},{cz:.2f}) "
                f"actual=({self._local_x:.2f},{self._local_y:.2f},{self._local_z:.2f})",
                throttle_duration_sec=0.5,
            )
            time.sleep(step_interval)

        # Wait for drone to actually arrive
        # XY tolerance: 0.3m  |  Z tolerance: 0.4m (Z drifts during XY movement)
        # If local_x/y are still 0 (px4_sensor_reader not publishing them yet),
        # fall back to time-based arrival: wait move_time + 3s buffer
        xy_feedback_ok = False
        t0 = time.time()
        move_time = total_dist / self._move_speed
        fallback_wait = move_time + 3.0

        while time.time() - t0 < timeout:
            ex = abs(self._local_x - target_x)
            ey = abs(self._local_y - target_y)
            ez = abs(self._local_z - target_z)

            # Check if we have real XY feedback (not stuck at 0,0)
            if self._local_x != 0.0 or self._local_y != 0.0:
                xy_feedback_ok = True

            if xy_feedback_ok:
                # Real feedback: check XY + Z
                if ex < 0.3 and ey < 0.3 and ez < 0.4:
                    self.get_logger().info(
                        f"[MOVE] {label} REACHED ✓  "
                        f"pos=({self._local_x:.2f},{self._local_y:.2f},{self._local_z:.2f})"
                    )
                    return True
            else:
                # No XY feedback: use time-based fallback
                elapsed = time.time() - t0
                if elapsed >= fallback_wait:
                    self.get_logger().info(
                        f"[MOVE] {label} TIME-BASED REACHED "
                        f"({elapsed:.1f}s >= {fallback_wait:.1f}s) "
                        f"[no XY feedback from px4_sensor_reader]"
                    )
                    return True

            self.get_logger().info(
                f"  [{label}] waiting... err=({ex:.2f},{ey:.2f},{ez:.2f})m "
                f"{'[XY feedback OK]' if xy_feedback_ok else '[no XY feedback — time fallback]'}",
                throttle_duration_sec=0.5,
            )
            time.sleep(0.1)

        self.get_logger().warn(f"[MOVE] {label} not reached within {timeout:.0f}s")
        return False

    # ── main sequence ────────────────────────────────────────────────────────

    def run_sequence(self):

        # ── STEP 0: wait for MAVROS connection ──────────────────────────────
        self.get_logger().info("[WAIT] Waiting for MAVROS connection via /px4/state...")
        t0 = time.time()
        while not self._connected:
            if time.time() - t0 > self._connect_timeout:
                self.get_logger().error(
                    f"[ABORT] No /px4/state received after {self._connect_timeout}s\n"
                    "  Make sure px4_sensor_reader is running:\n"
                    "  ros2 run drone px4_sensor_reader"
                )
                rclpy.shutdown(); return
            time.sleep(0.5)
        self.get_logger().info(f"[WAIT] Connected ✓  mode={self._mode}  z={self._local_z:.2f}m")

        # ── STEP 1: pre-stream setpoints BEFORE switching to OFFBOARD ────────
        # PX4 requires setpoints in the buffer before OFFBOARD mode activates.
        # Without this, the mode switch will be rejected.
        self.get_logger().info("[PRESTREAM] Streaming setpoints for 2 seconds...")
        hold_x = self._local_x if self._xy_hold else 0.0
        hold_y = self._local_y if self._xy_hold else 0.0
        hold_z_ground = self._local_z  # initial position (on ground)

        self._set_sp(hold_x, hold_y, hold_z_ground)
        time.sleep(2.0)  # allow ~40 setpoints to be sent (20Hz × 2s)

        self.get_logger().info(
            f"[PRESTREAM] Done — holding XY=({hold_x:.2f}, {hold_y:.2f}) "
            f"Z={hold_z_ground:.2f}m"
        )

        # ── STEP 2: ARM ─────────────────────────────────────────────────────
        self.get_logger().info("\n[STEP 1] ARM drone...")
        t0 = time.time()
        attempt = 0
        armed_ok = False
        while time.time() - t0 < self._arm_timeout:
            attempt += 1
            self.get_logger().info(
                f"[ARM] Attempt #{attempt} | mode={self._mode} | "
                f"remaining {self._arm_timeout - (time.time() - t0):.0f}s"
            )
            if self._arm(True):
                time.sleep(1.0)
                if self._armed:
                    armed_ok = True
                    break
            self.get_logger().warn("[ARM] Not armed yet — waiting 2s...")
            time.sleep(2.0)

        if not armed_ok:
            self.get_logger().error(
                    f"[ABORT] Could not ARM after {self._arm_timeout}s\n"
                    "  Tip: check that px4_sensor_reader is running and EKF has converged"
            )
            rclpy.shutdown(); return

        self.get_logger().info(f"[ARM] ARMED ✓  mode={self._mode}")

        # ── STEP 3: Switch to OFFBOARD ──────────────────────────────────────
        self.get_logger().info("\n[STEP 2] Switch → OFFBOARD...")
        if not self._set_mode("OFFBOARD"):
            self.get_logger().error("[ABORT] Failed to switch to OFFBOARD")
            self._arm(False)
            rclpy.shutdown(); return

        # Wait for mode confirmation
        t0 = time.time()
        while self._mode != "OFFBOARD" and time.time() - t0 < 5.0:
            time.sleep(0.1)
        if self._mode != "OFFBOARD":
            self.get_logger().error(
                    f"[ABORT] Mode did not change to OFFBOARD (current: {self._mode})\n"
                    "  Setpoints may not have been streamed long enough before switching"
            )
            self._arm(False)
            rclpy.shutdown(); return

        self.get_logger().info(f"[OFFBOARD] Mode active ✓")

        # ── STEP 4: TAKEOFF — raise setpoint z ──────────────────────────────
        target_z = hold_z_ground + self._target_alt
        self.get_logger().info(
            f"\n[STEP 3] TAKEOFF → z_target={target_z:.2f}m "
            f"(ground={hold_z_ground:.2f}m + {self._target_alt:.1f}m)"
        )

        self._set_sp(hold_x, hold_y, target_z)
        climb_timeout = self._target_alt * 6.0 + 15.0
        if not self._wait_altitude(target_z, tolerance=0.20, stable_secs=1.5, timeout=climb_timeout):
            self.get_logger().warn(
                "[TAKEOFF] Altitude not reached within timeout, continuing to hover..."
            )
        else:
            self.get_logger().info(
                f"[TAKEOFF] Altitude reached ✓  z={self._local_z:.2f}m"
            )

        # ── STEP 5: Brief hover before movement ─────────────────────────────
        self.get_logger().info(f"\n[STEP 4] HOVER 3 seconds before movement...")
        for i in range(3):
            self.get_logger().info(
                f"  Hover {3-i}s | z={self._local_z:.2f}m | mode={self._mode}"
            )
            time.sleep(1.0)

        # ── STEP 5: MOVEMENT TEST — forward, back, right, left ──────────────
        d = self._move_dist
        z = target_z  # tetap di ketinggian takeoff

        self.get_logger().info(
            f"\n[STEP 5] MOVEMENT TEST — dist={d:.1f}m speed={self._move_speed:.1f}m/s"
        )
        self.get_logger().info(
            "  Sequence: FWD → HOME → RIGHT → HOME → BACK → HOME → LEFT → HOME"
        )

        # Save home position (position after takeoff)
        home_x = hold_x
        home_y = hold_y

        # ENU frame: X = East, Y = North
        # Forward = +Y (North)
        # Back    = -Y (South)
        # Right   = +X (East)
        # Left    = -X (West)

        movements = [
            (home_x,     home_y + d, z,  "FWD (+Y)"),
            (home_x,     home_y,     z,  "HOME"),
            (home_x + d, home_y,     z,  "RIGHT (+X)"),
            (home_x,     home_y,     z,  "HOME"),
            (home_x,     home_y - d, z,  "BACK (-Y)"),
            (home_x,     home_y,     z,  "HOME"),
            (home_x - d, home_y,     z,  "LEFT (-X)"),
            (home_x,     home_y,     z,  "HOME"),
        ]

        for tx, ty, tz, label in movements:
            self._move_to(tx, ty, tz, label=label)
            # Re-assert exact setpoint to correct any Z drift before pausing
            self._set_sp(tx, ty, tz)
            self.get_logger().info(f"  [PAUSE] {self._move_pause:.0f}s at {label}")
            time.sleep(self._move_pause)

        self.get_logger().info("[STEP 5] Movement test complete ✓")

        # ── STEP 6: LAND — gradually lower setpoint z ───────────────────────
        self.get_logger().info("\n[STEP 6] LAND...")
        self._descend_to_ground(hold_x, hold_y, hold_z_ground)

        # Wait for drone to fully land
        land_timeout = 30.0
        t0 = time.time()
        while time.time() - t0 < land_timeout:
            if self._local_z < hold_z_ground + 0.3:
                self.get_logger().info(f"[LAND] Touchdown ✓  z={self._local_z:.2f}m")
                break
            self.get_logger().info(
                f"  Landing... z={self._local_z:.2f}m | mode={self._mode}",
                throttle_duration_sec=1.0,
            )
            time.sleep(0.3)
        else:
            self.get_logger().warn(
                f"[LAND] Timeout {land_timeout:.0f}s — z={self._local_z:.2f}m\n"
                "  Lanjut disarm..."
            )

        # ── STEP 7: DISARM ────────────────────────────────────────────────────
        self.get_logger().info("\n[STEP 7] DISARM...")

        # If still airborne after landing sequence, switch to AUTO.LAND as safety net
        if self._local_z > hold_z_ground + 0.5:
            self.get_logger().warn(
                f"[DISARM] Still airborne z={self._local_z:.2f}m > "
                f"{hold_z_ground + 0.5:.2f}m — switching to AUTO.LAND"
            )
            self._set_mode("AUTO.LAND")
            t0 = time.time()
            while time.time() - t0 < 30.0:
                if self._local_z < hold_z_ground + 0.4:
                    self.get_logger().info(f"[DISARM] AUTO.LAND touchdown z={self._local_z:.2f}m")
                    break
                self.get_logger().info(
                    f"  AUTO.LAND... z={self._local_z:.2f}m",
                    throttle_duration_sec=1.0,
                )
                time.sleep(0.3)

        # Wait for PX4 auto-disarm (PX4 auto-disarms ~5s after landing)
        self.get_logger().info("[DISARM] Waiting for PX4 auto-disarm...")
        t0 = time.time()
        while time.time() - t0 < 10.0:
            if not self._armed:
                self.get_logger().info("[DISARM] Auto-disarm ✓")
                break
            time.sleep(0.3)
        else:
            # If auto-disarm didn't happen, force manual disarm
            self.get_logger().info("[DISARM] Auto-disarm timeout, forcing manual disarm...")
            self._arm(False)

        # Switch back to MANUAL
        self._set_mode("MANUAL")

        self.get_logger().info("")
        self.get_logger().info("=" * 60)
        self.get_logger().info("  SEQUENCE COMPLETE ✓")
        self.get_logger().info(f"  Final z = {self._local_z:.2f}m")
        self.get_logger().info("=" * 60)
        rclpy.shutdown()


def main(args=None):
    rclpy.init(args=args)
    node = TakeoffLandNode()

    executor = MultiThreadedExecutor()
    executor.add_node(node)

    seq_thread = threading.Thread(target=node.run_sequence, daemon=True)
    seq_thread.start()

    try:
        executor.spin()
    except KeyboardInterrupt:
        node.get_logger().warn("\n[INTERRUPT] Emergency land — descending to z=0...")
        try:
            # Immediately lower setpoint to ground
            node._set_sp(node._sp_x, node._sp_y, 0.0)
            time.sleep(3.0)
            node._arm(False)
        except Exception:
            pass
    finally:
        executor.shutdown()
        node.destroy_node()


if __name__ == "__main__":
    main()