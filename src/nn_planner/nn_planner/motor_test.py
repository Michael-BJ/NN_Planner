#!/usr/bin/env python3
"""
motor_test.py
=============
Test semua 4 motor dengan kecepatan SAMA.
Urutan: tunggu EKF → ARM (tanpa setpoint) → kirim actuator → OFFBOARD.

Usage:
    ros2 run drone motor_test
    ros2 run drone motor_test --ros-args -p throttle:=0.3 -p duration:=8.0

Parameters:
    throttle : kecepatan motor 0.0–0.6 (default: 0.25)
    duration : berapa detik motor spin (default: 5.0)
"""

import json
import threading
import time

import rclpy
from rclpy.node import Node
from mavros_msgs.msg import ActuatorControl, StatusText
from mavros_msgs.srv import CommandBool, CommandLong, SetMode
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from std_msgs.msg import Header, String

SENSOR_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    history=HistoryPolicy.KEEP_LAST,
    depth=10,
    durability=DurabilityPolicy.VOLATILE,
)


class MotorTestNode(Node):

    def __init__(self):
        super().__init__("motor_test")

        self.declare_parameter("throttle", 0.25)
        self.declare_parameter("duration", 5.0)

        self._throttle = max(0.0, min(0.6, float(self.get_parameter("throttle").value)))
        self._duration = float(self.get_parameter("duration").value)

        # State dari px4_sensor_reader
        self._connected = False
        self._armed     = False
        self._speed     = 999.0
        self._mag_ut    = 0.0
        self._running   = False

        # Subscribe
        self.create_subscription(String,     "/px4/state",              self._cb_state,      10)
        self.create_subscription(String,     "/px4/sensors",            self._cb_sensors,    10)
        self.create_subscription(StatusText, "/mavros/statustext/recv", self._cb_statustext, SENSOR_QOS)

        # Publisher actuator control (belum aktif sebelum ARM)
        self._pub_act = self.create_publisher(ActuatorControl, "/mavros/actuator_control", 10)

        # Services
        self._arming_client = self.create_client(CommandBool, "/mavros/cmd/arming")
        self._mode_client   = self.create_client(SetMode,     "/mavros/set_mode")
        self._cmd_client    = self.create_client(CommandLong, "/mavros/cmd/command")

        self.get_logger().info("=" * 55)
        self.get_logger().info("  Motor Test — 4 motor kecepatan SAMA")
        self.get_logger().info(f"  Throttle : {self._throttle:.2f}  (max aman: 0.6)")
        self.get_logger().info(f"  Durasi   : {self._duration:.0f} detik")
        self.get_logger().info("  Ctrl+C   = stop motor seketika")
        self.get_logger().info("=" * 55)

        threading.Thread(target=self._run_sequence, daemon=True).start()

    # ── Callbacks ─────────────────────────────────────────────────────────────

    def _cb_state(self, msg: String):
        try:
            d = json.loads(msg.data)
            self._connected = d.get("connected", False)
            self._armed     = d.get("armed", False)
        except Exception:
            pass

    def _cb_sensors(self, msg: String):
        try:
            d = json.loads(msg.data)
            if "velocity" in d and d["velocity"]:
                self._speed = d["velocity"].get("speed", 999.0)
            if "mag" in d and d["mag"]:
                self._mag_ut = d["mag"].get("strength_uT", 0.0)
        except Exception:
            pass

    def _cb_statustext(self, msg: StatusText):
        self.get_logger().info(f"[PX4] {msg.text}")

    # ── Actuator control ──────────────────────────────────────────────────────

    def _publish_motors(self, value: float):
        msg = ActuatorControl()
        msg.header = Header()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.group_mix = ActuatorControl.PX4_MIX_FLIGHT_CONTROL
        msg.controls  = [float(value)] * 4 + [0.0] * 4
        try:
            self._pub_act.publish(msg)
        except Exception:
            pass

    # ── Service helpers ───────────────────────────────────────────────────────

    def _call(self, client, request, timeout=8.0):
        if not client.wait_for_service(timeout_sec=5.0):
            return None
        future = client.call_async(request)
        deadline = time.time() + timeout
        while not future.done():
            if time.time() > deadline:
                return None
            time.sleep(0.05)
        return future.result()

    def _set_mode(self, mode: str) -> bool:
        req = SetMode.Request()
        req.custom_mode = mode
        res = self._call(self._mode_client, req)
        ok = res is not None and res.mode_sent
        self.get_logger().info(f"[MODE] → {mode} {'✓' if ok else '✗'}")
        return ok

    def _arm(self, value: bool) -> bool:
        req = CommandBool.Request()
        req.value = value
        res = self._call(self._arming_client, req)
        if res and res.success:
            self.get_logger().info(f"[ARM] {'ARMED' if value else 'DISARMED'} ✓")
            return True
        if value:
            self.get_logger().warn("[ARM] Normal arm ditolak, coba force arm...")
            req2 = CommandLong.Request()
            req2.command = 400
            req2.param1  = 1.0
            req2.param2  = 21196.0
            res2 = self._call(self._cmd_client, req2)
            if res2 and res2.success:
                self.get_logger().info("[ARM] Force ARM ✓")
                return True
        code = res.result if res else '?'
        self.get_logger().error(f"[ARM] Gagal (result={code})")
        return False

    # ── Main sequence ─────────────────────────────────────────────────────────

    def _run_sequence(self):

        # STEP 0: Tunggu MAVROS
        self.get_logger().info("[WAIT] Menunggu MAVROS connect...")
        t0 = time.time()
        while not self._connected:
            if time.time() - t0 > 30.0:
                self.get_logger().error("[ABORT] MAVROS timeout 30s")
                self._shutdown(); return
            time.sleep(0.5)
        self.get_logger().info("[WAIT] MAVROS connected ✓")

        # STEP 1: Tunggu EKF konvergen
        self.get_logger().info("[WAIT] Tunggu EKF (speed < 0.2 m/s)...")
        ekf_ok_since = None
        while True:
            if self._speed < 0.2 and self._mag_ut > 5.0:
                if ekf_ok_since is None:
                    ekf_ok_since = time.time()
                stabil = time.time() - ekf_ok_since
                self.get_logger().info(
                    f"[EKF] speed={self._speed:.2f}m/s  mag={self._mag_ut:.1f}µT  "
                    f"stabil {stabil:.1f}/3.0s",
                    throttle_duration_sec=1.0,
                )
                if stabil >= 3.0:
                    break
            else:
                ekf_ok_since = None
                self.get_logger().info(
                    f"[EKF] Belum siap — speed={self._speed:.2f}m/s  mag={self._mag_ut:.1f}µT",
                    throttle_duration_sec=2.0,
                )
            time.sleep(0.3)
        self.get_logger().info("[EKF] Konvergen ✓")

        # STEP 2: ARM dulu — TANPA kirim setpoint OFFBOARD dulu
        # (setpoint nol justru bikin PX4 reject ARM)
        self.get_logger().info("[STEP 1] ARM drone...")
        if not self._arm(True):
            self.get_logger().error(
                "[ABORT] ARM gagal — cek pesan [PX4] di atas\n"
                "  Tips: pastikan px4_sensor_reader berjalan dan EKF sudah stabil"
            )
            self._shutdown(); return

        # STEP 3: Segera kirim setpoint dan switch OFFBOARD
        self.get_logger().info("[STEP 2] Kirim setpoint → switch OFFBOARD...")
        self._running = True

        # Kirim zero setpoint cepat selama 0.5 detik agar OFFBOARD bisa aktif
        t_prep = time.time()
        while time.time() - t_prep < 0.6:
            self._publish_motors(0.0)
            time.sleep(0.05)

        if not self._set_mode("OFFBOARD"):
            self.get_logger().error("[ABORT] Tidak bisa OFFBOARD")
            self._arm(False)
            self._shutdown(); return

        # STEP 4: Spin semua motor dengan throttle sama
        self.get_logger().info(
            f"[STEP 3] Motor ON — throttle={self._throttle:.2f} x 4 motor"
        )
        t_end = time.time() + self._duration
        while time.time() < t_end:
            self._publish_motors(self._throttle)
            remaining = t_end - time.time()
            self.get_logger().info(
                f"  Motor 1-4: {self._throttle:.2f}  |  sisa {remaining:.1f}s",
                throttle_duration_sec=1.0,
            )
            time.sleep(0.05)

        # STEP 5: Stop dan disarm
        self.get_logger().info("[STEP 4] Motor OFF + DISARM...")
        for _ in range(20):
            self._publish_motors(0.0)
            time.sleep(0.05)
        self._arm(False)
        self._set_mode("MANUAL")

        self.get_logger().info("")
        self.get_logger().info("=" * 55)
        self.get_logger().info("  Motor Test SELESAI ✓")
        self.get_logger().info("=" * 55)
        self._shutdown()

    def _shutdown(self):
        try:
            rclpy.shutdown()
        except Exception:
            pass

    def destroy_node(self):
        if self._running:
            try:
                for _ in range(10):
                    self._publish_motors(0.0)
                    time.sleep(0.05)
                self._arm(False)
            except Exception:
                pass
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = MotorTestNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()


if __name__ == "__main__":
    main()
