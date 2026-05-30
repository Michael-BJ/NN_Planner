#!/usr/bin/env python3
"""
ab_mission_node.py
==================
Misi A→B dengan obstacle avoidance berbasis VFH + depth camera.

Alur:
  1. Tunggu MAVROS connect (via /px4/state dari px4_sensor_reader)
  2. Pre-stream setpoint (syarat OFFBOARD PX4)
  3. ARM + switch OFFBOARD
  4. Takeoff ke target_alt
  5. Terbang dari A=(0,0,alt) menuju B=(goal_x,0,alt)
     • Maju sepanjang sumbu +X (East) dengan kecepatan forward_speed
     • Steering lateral dari VFH: steer_deg+ = kanan (-Y), steer_deg- = kiri (+Y)
     • state='stop' → hover (semua arah terblokir)
  6. Land di sekitar B

Parameter:
    target_alt    : ketinggian terbang (m)         default: 2.0
    goal_x        : jarak target ke depan (m ENU)  default: 20.0
    forward_speed : kecepatan maju (m/s)           default: 0.3
    arrive_dist   : jarak dianggap tiba di B (m)   default: 1.0
    max_lateral   : batas penyimpangan lateral (m) default: 5.0
    setpoint_rate : frekuensi publish setpoint (Hz) default: 20.0
    arm_timeout   : batas waktu ARM (s)            default: 30.0
    connect_timeout: batas waktu connect (s)       default: 30.0

Koordinat:
    ENU frame (MAVROS) — x=East, y=North, z=Up
    Drone menghadap +X (East); VFH steer_deg positif = belok kanan = -Y

Topics:
    Subscribe : /px4/state              (std_msgs/String JSON)
                /px4/sensors            (std_msgs/String JSON)
                /vfh/movement_direction (std_msgs/String JSON)
    Publish   : /mavros/setpoint_position/local (geometry_msgs/PoseStamped)
    Service   : /mavros/cmd/arming      (CommandBool)
                /mavros/set_mode        (SetMode)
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


class ABMissionNode(Node):

    def __init__(self):
        super().__init__("ab_mission_node")

        # ── parameters ──────────────────────────────────────────────────────
        self.declare_parameter("target_alt",     2.0)
        self.declare_parameter("goal_x",        20.0)
        self.declare_parameter("forward_speed",  0.3)
        self.declare_parameter("arrive_dist",    1.0)
        self.declare_parameter("max_lateral",    5.0)
        self.declare_parameter("setpoint_rate", 20.0)
        self.declare_parameter("arm_timeout",   30.0)
        self.declare_parameter("connect_timeout",30.0)
        self.declare_parameter("land_speed",     0.4)

        self._alt           = float(self.get_parameter("target_alt").value)
        self._goal_x        = float(self.get_parameter("goal_x").value)
        self._fwd_speed     = float(self.get_parameter("forward_speed").value)
        self._arrive_dist   = float(self.get_parameter("arrive_dist").value)
        self._max_lateral   = float(self.get_parameter("max_lateral").value)
        self._sp_rate       = float(self.get_parameter("setpoint_rate").value)
        self._arm_timeout   = float(self.get_parameter("arm_timeout").value)
        self._conn_timeout  = float(self.get_parameter("connect_timeout").value)
        self._land_speed    = float(self.get_parameter("land_speed").value)

        # ── PX4 / MAVROS state ───────────────────────────────────────────────
        self._connected  = False
        self._armed      = False
        self._mode       = ""
        self._local_x    = 0.0
        self._local_y    = 0.0
        self._local_z    = 0.0

        # ── VFH state ────────────────────────────────────────────────────────
        self._vfh_state    = "unknown"   # 'move' | 'avoid' | 'stop'
        self._vfh_steer    = 0.0         # degrees; positif=kanan=-Y
        self._vfh_obstacle = "none"
        self._vfh_lock     = threading.Lock()
        self._last_vfh_t   = 0.0

        # ── active setpoint (diupdate oleh mission thread) ───────────────────
        self._sp_x    = 0.0
        self._sp_y    = 0.0
        self._sp_z    = 0.0
        self._sp_lock = threading.Lock()

        # ── publishers / subscribers / services ─────────────────────────────
        self._pub_sp = self.create_publisher(
            PoseStamped, "/mavros/setpoint_position/local", 10
        )
        self.create_subscription(String, "/px4/state",              self._cb_state,   10)
        self.create_subscription(String, "/px4/sensors",            self._cb_sensors, 10)
        self.create_subscription(String, "/vfh/movement_direction", self._cb_vfh,     10)

        self._arming_client = self.create_client(CommandBool, "/mavros/cmd/arming")
        self._mode_client   = self.create_client(SetMode,     "/mavros/set_mode")

        # ── setpoint timer (jalan terus, stream ke PX4) ─────────────────────
        self._sp_timer = self.create_timer(1.0 / self._sp_rate, self._publish_setpoint)

        self._log_header()

    # ── header log ───────────────────────────────────────────────────────────

    def _log_header(self):
        self.get_logger().info("=" * 62)
        self.get_logger().info("  A→B Mission Node  |  VFH Obstacle Avoidance")
        self.get_logger().info("=" * 62)
        self.get_logger().info(f"  A = (0, 0, {self._alt}m)")
        self.get_logger().info(f"  B = ({self._goal_x}, 0, {self._alt}m)  [ENU / East]")
        self.get_logger().info(f"  Kecepatan : {self._fwd_speed} m/s forward")
        self.get_logger().info(f"  Tiba jika : dist < {self._arrive_dist} m dari B")
        self.get_logger().info(f"  Lateral   : max ±{self._max_lateral} m")
        self.get_logger().info(f"  VFH source: /vfh/movement_direction")
        self.get_logger().info("-" * 62)

    # ── callbacks ────────────────────────────────────────────────────────────

    def _cb_state(self, msg: String):
        try:
            d = json.loads(msg.data)
            prev = self._connected
            self._connected = d.get("connected", False)
            self._armed     = d.get("armed",     False)
            self._mode      = d.get("mode",      "")
            if not prev and self._connected:
                self.get_logger().info("[STATE] MAVROS CONNECTED ✓")
        except Exception:
            pass

    def _cb_sensors(self, msg: String):
        try:
            d = json.loads(msg.data)
            if "local_x" in d:
                self._local_x = d["local_x"]
            if "local_y" in d:
                self._local_y = d["local_y"]
            if "local_z" in d:
                self._local_z = d["local_z"]
        except Exception:
            pass

    def _cb_vfh(self, msg: String):
        try:
            d = json.loads(msg.data)
            with self._vfh_lock:
                self._vfh_state    = d.get("state",    "unknown")
                self._vfh_steer    = float(d.get("steer_deg") or 0.0)
                self._vfh_obstacle = d.get("obstacle", "none")
                self._last_vfh_t   = time.time()
        except Exception:
            pass

    # ── setpoint publisher ────────────────────────────────────────────────────

    def _publish_setpoint(self):
        msg = PoseStamped()
        msg.header.stamp    = self.get_clock().now().to_msg()
        msg.header.frame_id = "map"
        with self._sp_lock:
            msg.pose.position.x = self._sp_x
            msg.pose.position.y = self._sp_y
            msg.pose.position.z = self._sp_z
        msg.pose.orientation.w = 1.0   # yaw = 0 (facing East = +X)
        self._pub_sp.publish(msg)

    def _set_sp(self, x: float, y: float, z: float):
        with self._sp_lock:
            self._sp_x = x
            self._sp_y = y
            self._sp_z = z

    # ── service helpers ───────────────────────────────────────────────────────

    def _call(self, client, request, timeout: float = 8.0):
        future   = client.call_async(request)
        deadline = time.time() + timeout
        while not future.done():
            if time.time() > deadline:
                return None
            time.sleep(0.05)
        return future.result()

    def _set_mode(self, mode: str) -> bool:
        if not self._mode_client.wait_for_service(timeout_sec=5.0):
            self.get_logger().error("[MODE] Service not available")
            return False
        req = SetMode.Request()
        req.custom_mode = mode
        res = self._call(self._mode_client, req)
        if res and res.mode_sent:
            self.get_logger().info(f"[MODE] → {mode} ✓")
            return True
        self.get_logger().error(f"[MODE] Failed: {mode}")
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
        self.get_logger().warn(f"[ARM] Rejected (result={code})")
        return False

    # ── altitude wait ─────────────────────────────────────────────────────────

    def _wait_altitude(self, target_z: float, tol: float = 0.2,
                       stable_s: float = 1.5, timeout: float = 60.0) -> bool:
        stable_since = None
        t0 = time.time()
        while time.time() - t0 < timeout:
            err = abs(self._local_z - target_z)
            if err <= tol:
                stable_since = stable_since or time.time()
                if time.time() - stable_since >= stable_s:
                    return True
            else:
                stable_since = None
            self.get_logger().info(
                f"[ALT] z={self._local_z:.2f}/{target_z:.2f}m err={err:.2f}m",
                throttle_duration_sec=1.0,
            )
            time.sleep(0.1)
        return False

    # ── landing ───────────────────────────────────────────────────────────────

    def _descend(self, hold_x: float, hold_y: float, ground_z: float):
        interval  = 0.2
        step      = self._land_speed * interval
        current_z = self._local_z
        target_z  = ground_z + 0.05
        self.get_logger().info(f"[LAND] Descending {current_z:.2f}m → {ground_z:.2f}m")
        while current_z > target_z:
            current_z = max(target_z, current_z - step)
            self._set_sp(hold_x, hold_y, current_z)
            time.sleep(interval)
        self._set_sp(hold_x, hold_y, ground_z)
        time.sleep(1.5)

    # ── A→B mission loop ──────────────────────────────────────────────────────

    def _fly_a_to_b(self, ground_z: float) -> None:
        """
        Terbang dari posisi saat ini ke B=(goal_x, 0, alt).
        Steering lateral berdasarkan VFH steer_deg.

        Koordinat ENU, drone menghadap +X:
          VFH steer_deg > 0 → belok kanan → +angle dari sumbu +X (clockwise) → -Y
          VFH steer_deg < 0 → belok kiri  → -angle dari sumbu +X (CCW)       → +Y
          Rumus: effective_angle = atan2(B_y - sp_y, B_x - sp_x) - steer_rad
        """
        target_z  = ground_z + self._alt
        B_x       = self._goal_x
        B_y       = 0.0

        step_dt   = 0.1   # 10Hz mission loop
        step_size = self._fwd_speed * step_dt

        self.get_logger().info("=" * 62)
        self.get_logger().info(f"[MISSION] START  A→B  |  B=({B_x:.1f}, {B_y:.1f}, {target_z:.1f})")
        self.get_logger().info("=" * 62)

        t_start      = time.time()
        last_log_t   = 0.0
        stall_count  = 0   # berapa lama state=stop berturut-turut

        while True:
            # ── cek apakah sudah tiba di B ──────────────────────────────────
            dist_to_B = math.hypot(self._sp_x - B_x, self._sp_y - B_y)
            if dist_to_B < self._arrive_dist:
                self.get_logger().info(
                    f"[MISSION] ✓ TIBA di B! "
                    f"pos_sp=({self._sp_x:.2f},{self._sp_y:.2f})  "
                    f"dist={dist_to_B:.2f}m  t={time.time()-t_start:.1f}s"
                )
                break

            # ── VFH state ────────────────────────────────────────────────────
            with self._vfh_lock:
                state    = self._vfh_state
                steer    = self._vfh_steer
                obstacle = self._vfh_obstacle
                vfh_age  = time.time() - self._last_vfh_t

            # Jika VFH belum publish atau terlalu lama (>1s) → maju pelan tanpa koreksi
            if vfh_age > 1.0:
                state = "move"
                steer = 0.0

            # ── hitung gerakan ───────────────────────────────────────────────
            if state == "stop":
                # Semua arah terblokir → hover di tempat
                stall_count += 1
                if stall_count % 50 == 0:
                    self.get_logger().warn(
                        f"[MISSION] VFH=STOP {stall_count*step_dt:.0f}s — "
                        "drone hover, menunggu jalur terbuka..."
                    )
            else:
                stall_count = 0
                steer = max(-40.0, min(40.0, steer))   # clamp ±40°

                # Sudut arah ke B dari posisi setpoint saat ini
                dx          = B_x - self._sp_x
                dy          = B_y - self._sp_y
                angle_to_B  = math.atan2(dy, dx)   # rad, ENU

                # VFH correction: positif = belok kanan = clockwise = -angle dalam ENU
                steer_rad    = math.radians(steer)
                eff_angle    = angle_to_B - steer_rad

                # Update setpoint
                new_sp_x = self._sp_x + step_size * math.cos(eff_angle)
                new_sp_y = self._sp_y + step_size * math.sin(eff_angle)

                # Jangan melebihi B dalam arah +x
                new_sp_x = min(new_sp_x, B_x)

                # Clamp lateral
                new_sp_y = max(-self._max_lateral, min(self._max_lateral, new_sp_y))

                self._set_sp(new_sp_x, new_sp_y, target_z)

            # ── log setiap 2 detik ───────────────────────────────────────────
            now = time.time()
            if now - last_log_t >= 2.0:
                last_log_t = now
                self.get_logger().info(
                    f"[MISSION] t={now-t_start:.0f}s | "
                    f"sp=({self._sp_x:.2f},{self._sp_y:.2f},{self._sp_z:.2f}) | "
                    f"actual=({self._local_x:.2f},{self._local_y:.2f},{self._local_z:.2f}) | "
                    f"vfh={state} steer={steer:.1f}° obs={obstacle} | "
                    f"dist_B={dist_to_B:.2f}m"
                )

            time.sleep(step_dt)

    # ── main sequence ─────────────────────────────────────────────────────────

    def run_sequence(self):

        # STEP 0: tunggu MAVROS
        self.get_logger().info("[WAIT] Tunggu MAVROS via /px4/state...")
        t0 = time.time()
        while not self._connected:
            if time.time() - t0 > self._conn_timeout:
                self.get_logger().error("[ABORT] Tidak ada /px4/state. Jalankan px4_sensor_reader!")
                rclpy.shutdown(); return
            time.sleep(0.5)
        self.get_logger().info(f"[WAIT] Connected ✓  mode={self._mode}  z={self._local_z:.2f}m")

        ground_z = self._local_z  # ketinggian awal (di atas tanah)
        hold_x   = self._local_x
        hold_y   = self._local_y

        # STEP 1: pre-stream setpoint sebelum OFFBOARD
        self.get_logger().info("[PRESTREAM] Stream setpoint 2 detik...")
        self._set_sp(hold_x, hold_y, ground_z)
        time.sleep(2.0)

        # STEP 2: ARM
        self.get_logger().info("[ARM] Arming drone...")
        t0       = time.time()
        armed_ok = False
        while time.time() - t0 < self._arm_timeout:
            if self._arm(True):
                time.sleep(1.0)
                if self._armed:
                    armed_ok = True; break
            time.sleep(2.0)
        if not armed_ok:
            self.get_logger().error("[ABORT] Gagal ARM. Cek EKF convergence.")
            rclpy.shutdown(); return

        # STEP 3: OFFBOARD
        self.get_logger().info("[OFFBOARD] Switch mode...")
        if not self._set_mode("OFFBOARD"):
            self._arm(False); rclpy.shutdown(); return
        t0 = time.time()
        while self._mode != "OFFBOARD" and time.time() - t0 < 5.0:
            time.sleep(0.1)
        if self._mode != "OFFBOARD":
            self.get_logger().error(f"[ABORT] Mode belum OFFBOARD (mode={self._mode})")
            self._arm(False); rclpy.shutdown(); return
        self.get_logger().info("[OFFBOARD] Aktif ✓")

        # STEP 4: TAKEOFF
        target_z = ground_z + self._alt
        self.get_logger().info(f"[TAKEOFF] Target z={target_z:.2f}m")
        self._set_sp(hold_x, hold_y, target_z)
        if not self._wait_altitude(target_z, timeout=self._alt * 6 + 15):
            self.get_logger().warn("[TAKEOFF] Timeout, lanjut misi...")
        self.get_logger().info(f"[TAKEOFF] z={self._local_z:.2f}m ✓")

        # hover 3 detik stabil sebelum mulai misi
        self.get_logger().info("[HOVER] 3 detik sebelum misi dimulai...")
        time.sleep(3.0)

        # STEP 5: MISI A→B
        self._set_sp(self._sp_x, self._sp_y, target_z)  # pastikan setpoint ada
        self._fly_a_to_b(ground_z)

        # hover di B 3 detik
        self.get_logger().info("[B] Hover di titik B 3 detik...")
        time.sleep(3.0)

        # STEP 6: LAND
        self.get_logger().info("[LAND] Mendarat...")
        self._descend(self._sp_x, self._sp_y, ground_z)

        # tunggu touchdown
        t0 = time.time()
        while time.time() - t0 < 30.0:
            if self._local_z < ground_z + 0.3:
                self.get_logger().info(f"[LAND] Touchdown ✓  z={self._local_z:.2f}m")
                break
            time.sleep(0.3)

        # STEP 7: DISARM
        self.get_logger().info("[DISARM] Menunggu auto-disarm...")
        t0 = time.time()
        while time.time() - t0 < 10.0:
            if not self._armed:
                self.get_logger().info("[DISARM] Auto-disarm ✓")
                break
            time.sleep(0.3)
        else:
            self._arm(False)

        self._set_mode("MANUAL")

        self.get_logger().info("")
        self.get_logger().info("=" * 62)
        self.get_logger().info("  MISI SELESAI ✓  A→B dengan obstacle avoidance")
        self.get_logger().info(f"  Posisi akhir: ({self._local_x:.2f}, {self._local_y:.2f}, {self._local_z:.2f})")
        self.get_logger().info("=" * 62)
        rclpy.shutdown()


# ── entry point ───────────────────────────────────────────────────────────────

def main(args=None):
    rclpy.init(args=args)
    node = ABMissionNode()

    executor = MultiThreadedExecutor()
    executor.add_node(node)

    seq_thread = threading.Thread(target=node.run_sequence, daemon=True)
    seq_thread.start()

    try:
        executor.spin()
    except KeyboardInterrupt:
        node.get_logger().warn("[INTERRUPT] Darurat — turun ke z=0...")
        try:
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
