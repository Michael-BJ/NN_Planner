#!/usr/bin/env python3
"""
control_command.py  (modifikasi — stop-before-avoid)
=====================================================
Perubahan dari versi asli:
  - Tambah state machine internal: MOVE → STOPPING → AVOIDING → MOVE
  - Saat VFH pertama kali detect obstacle (avoid/stop), drone BERHENTI DULU
    (setpoint di-freeze, tunggu kecepatan aktual < vel_stop_thr)
    sebelum mulai manuver menghindar.
  - Parameter baru:
      vel_stop_thr  : batas kecepatan (m/s) dianggap "sudah diam"  default: 0.15
      stop_timeout  : batas waktu tunggu drone berhenti (s)         default: 4.0

State machine _fly_a_to_b:
    MOVE     — setpoint bergerak normal ke B
    STOPPING — obstacle terdeteksi, setpoint di-freeze, tunggu diam
    AVOIDING — drone diam, setpoint mulai digeser mengikuti steer VFH
    (kembali ke MOVE otomatis saat VFH state == 'move')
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


# ── Internal mission phases ───────────────────────────────────────────────────
_PHASE_MOVE     = "MOVE"
_PHASE_STOPPING = "STOPPING"
_PHASE_AVOIDING = "AVOIDING"
_PHASE_STUCK    = "STUCK"      # semua sektor blokir → mundur lalu coba lagi


class ControlCommandNode(Node):

    def __init__(self):
        super().__init__("control_command")

        # ── parameters ──────────────────────────────────────────────────────
        self.declare_parameter("target_alt",       2.0)
        self.declare_parameter("goal_x",          15.0)
        self.declare_parameter("forward_speed",    0.3)
        self.declare_parameter("arrive_dist",      1.0)
        self.declare_parameter("max_lateral",      5.0)
        self.declare_parameter("setpoint_rate",   20.0)
        self.declare_parameter("arm_timeout",     30.0)
        self.declare_parameter("connect_timeout", 30.0)
        self.declare_parameter("land_speed",       0.4)
        # --- parameter baru ---
        self.declare_parameter("vel_stop_thr",     0.15)   # m/s
        self.declare_parameter("stop_timeout",     4.0)    # detik
        self.declare_parameter("stuck_timeout",    3.0)    # detik VFH=stop sebelum dianggap stuck
        self.declare_parameter("stuck_backup_dist",0.8)    # meter mundur saat stuck (tidak dipakai lagi, diganti max)
        self.declare_parameter("stuck_backup_spd", 0.2)    # m/s kecepatan mundur
        self.declare_parameter("stuck_max_backup", 4.0)    # meter — batas maksimum mundur
        self.declare_parameter("ekf_stable_tol",   0.08)   # m — toleransi drift z dianggap stabil
        self.declare_parameter("ekf_stable_dur",   2.0)    # detik — durasi stabil sebelum lanjut
        self.declare_parameter("ekf_timeout",     20.0)    # detik — batas tunggu EKF

        self._alt           = float(self.get_parameter("target_alt").value)
        self._goal_x        = float(self.get_parameter("goal_x").value)
        self._fwd_speed     = float(self.get_parameter("forward_speed").value)
        self._arrive_dist   = float(self.get_parameter("arrive_dist").value)
        self._max_lateral   = float(self.get_parameter("max_lateral").value)
        self._sp_rate       = float(self.get_parameter("setpoint_rate").value)
        self._arm_timeout   = float(self.get_parameter("arm_timeout").value)
        self._conn_timeout  = float(self.get_parameter("connect_timeout").value)
        self._land_speed    = float(self.get_parameter("land_speed").value)
        self._vel_stop_thr   = float(self.get_parameter("vel_stop_thr").value)
        self._stop_timeout   = float(self.get_parameter("stop_timeout").value)
        self._stuck_timeout  = float(self.get_parameter("stuck_timeout").value)
        self._stuck_back_d   = float(self.get_parameter("stuck_backup_dist").value)
        self._stuck_back_spd = float(self.get_parameter("stuck_backup_spd").value)
        self._stuck_max_backup = float(self.get_parameter("stuck_max_backup").value)
        self._ekf_tol        = float(self.get_parameter("ekf_stable_tol").value)
        self._ekf_stable_dur = float(self.get_parameter("ekf_stable_dur").value)
        self._ekf_timeout    = float(self.get_parameter("ekf_timeout").value)

        # ── PX4 / MAVROS state ───────────────────────────────────────────────
        self._connected  = False
        self._armed      = False
        self._mode       = ""
        self._local_x    = 0.0
        self._local_y    = 0.0
        self._local_z    = 0.0

        # kecepatan aktual dari /px4/sensors
        self._local_vx   = 0.0
        self._local_vy   = 0.0
        self._local_vz   = 0.0
        self._local_yaw  = 0.0   # yaw aktual drone (radian), dari px4/sensors

        # ── VFH state ────────────────────────────────────────────────────────
        self._vfh_state    = "unknown"
        self._vfh_steer    = 0.0
        self._vfh_obstacle = "none"
        self._vfh_lock     = threading.Lock()
        self._last_vfh_t   = 0.0

        # ── active setpoint ──────────────────────────────────────────────────
        self._sp_x    = 0.0
        self._sp_y    = 0.0
        self._sp_z    = 0.0
        self._sp_lock = threading.Lock()

        # ketinggian cruise — di-set SEKALI setelah takeoff confirm, tidak
        # berubah sampai fase landing. Semua _set_sp selama misi wajib pakai
        # nilai ini untuk Z agar ketinggian benar-benar static.
        self._cruise_z: float | None = None

        # daftar zona yang sudah terbukti menyebabkan stuck (narrow corridor)
        # format: [{"x": float, "y": float, "radius": float}, ...]
        # setpoint MOVE tidak boleh masuk ke radius zona ini
        self._blocked_zones: list[dict] = []

        # ── publishers / subscribers / services ─────────────────────────────
        self._pub_sp = self.create_publisher(
            PoseStamped, "/mavros/setpoint_position/local", 10
        )
        self.create_subscription(String, "/px4/state",              self._cb_state,   10)
        self.create_subscription(String, "/px4/sensors",            self._cb_sensors, 10)
        self.create_subscription(String, "/vfh/movement_direction", self._cb_vfh,     10)

        self._arming_client = self.create_client(CommandBool, "/mavros/cmd/arming")
        self._mode_client   = self.create_client(SetMode,     "/mavros/set_mode")

        self._sp_timer = self.create_timer(1.0 / self._sp_rate, self._publish_setpoint)

        self._log_header()

    # ── EKF stability wait ────────────────────────────────────────────────────

    def _wait_ekf_stable(self) -> float:
        """
        Tunggu sampai estimasi ketinggian EKF stabil sebelum ARM.

        Caranya: catat nilai local_z setiap 0.1 detik, cek apakah
        berubah lebih dari ekf_stable_tol meter selama ekf_stable_dur
        detik berturut-turut. Kalau ya → EKF dianggap converge.

        Returns: nilai ground_z yang stabil (meter).
        Kalau timeout → pakai nilai terakhir dengan warning.

        Kenapa penting:
          Saat PX4 SITL baru start, EKF butuh beberapa detik untuk
          converge dari sensor IMU + GPS/barometer. Sebelum converge,
          local_z bisa drift ±0.3–0.5m. Kalau ground_z diambil saat
          EKF belum stabil, takeoff_target_z = ground_z + 2.0m akan
          salah, dan drone akan terbang di ketinggian yang berbeda
          dari yang diinginkan.
        """
        self.get_logger().info(
            f"[EKF] Tunggu EKF stabil "
            f"(tol={self._ekf_tol}m, dur={self._ekf_stable_dur}s, "
            f"timeout={self._ekf_timeout}s)..."
        )

        t0           = time.time()
        stable_since = None
        z_ref        = self._local_z

        while True:
            elapsed = time.time() - t0

            if elapsed > self._ekf_timeout:
                self.get_logger().warn(
                    f"[EKF] Timeout {self._ekf_timeout}s — "
                    f"pakai z={self._local_z:.3f}m (mungkin belum converge)"
                )
                return self._local_z

            z_now = self._local_z
            drift = abs(z_now - z_ref)

            if drift > self._ekf_tol:
                # Masih bergerak — reset referensi dan timer stabil
                z_ref        = z_now
                stable_since = None
                self.get_logger().info(
                    f"[EKF] z drift {drift:.3f}m > tol {self._ekf_tol}m "
                    f"— reset timer  (z={z_now:.3f}m  t={elapsed:.1f}s)",
                    throttle_duration_sec=0.5,
                )
            else:
                # Dalam toleransi — mulai atau lanjutkan timer stabil
                if stable_since is None:
                    stable_since = time.time()
                    z_ref = z_now   # update referensi ke nilai stabil terbaru

                stable_dur = time.time() - stable_since
                self.get_logger().info(
                    f"[EKF] z={z_now:.3f}m  drift={drift:.3f}m  "
                    f"stable={stable_dur:.1f}/{self._ekf_stable_dur:.1f}s",
                    throttle_duration_sec=0.3,
                )

                if stable_dur >= self._ekf_stable_dur:
                    self.get_logger().info(
                        f"[EKF] ✓ Converge!  ground_z={z_now:.3f}m  "
                        f"t={elapsed:.1f}s"
                    )
                    return z_now

            time.sleep(0.1)

    # ── header log ───────────────────────────────────────────────────────────

    def _log_header(self):
        self.get_logger().info("=" * 62)
        self.get_logger().info("  Control Command Node  |  Stop-Before-Avoid VFH")
        self.get_logger().info("=" * 62)
        self.get_logger().info(f"  A = (0, 0, {self._alt}m)")
        self.get_logger().info(f"  B = ({self._goal_x}, 0, {self._alt}m)  [ENU / East]")
        self.get_logger().info(f"  Kecepatan      : {self._fwd_speed} m/s forward")
        self.get_logger().info(f"  vel_stop_thr   : {self._vel_stop_thr} m/s")
        self.get_logger().info(f"  stop_timeout   : {self._stop_timeout} s")
        self.get_logger().info(f"  stuck_timeout  : {self._stuck_timeout} s")
        self.get_logger().info(f"  stuck_backup   : {self._stuck_back_d} m @ {self._stuck_back_spd} m/s")
        self.get_logger().info(f"  Tiba jika      : dist < {self._arrive_dist} m dari B")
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
            if "local_x"  in d: self._local_x   = d["local_x"]
            if "local_y"  in d: self._local_y   = d["local_y"]
            if "local_z"  in d: self._local_z   = d["local_z"]
            if "vel_x"    in d: self._local_vx  = d["vel_x"]
            if "vel_y"    in d: self._local_vy  = d["vel_y"]
            if "vel_z"    in d: self._local_vz  = d["vel_z"]
            # yaw aktual drone dalam radian (ENU: 0=East, π/2=North)
            # px4_sensor_reader perlu publish field ini dari /mavros/local_position/pose
            if "yaw"      in d: self._local_yaw = d["yaw"]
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
            msg.pose.position.z = self._cruise_z if self._cruise_z is not None \
                                  else self._sp_z
        msg.pose.orientation.w = 1.0   # yaw fixed = 0° (hadap East)
        self._pub_sp.publish(msg)

    def _set_sp(self, x: float, y: float, z: float):
        """Set setpoint XYZ — gunakan hanya untuk takeoff dan landing."""
        with self._sp_lock:
            self._sp_x = x
            self._sp_y = y
            self._sp_z = z

    def _set_sp_xy(self, x: float, y: float):
        """Set setpoint XY selama misi cruise — Z selalu dari _cruise_z."""
        if self._cruise_z is None:
            raise RuntimeError("_cruise_z belum di-set. Panggil setelah takeoff confirm.")
        with self._sp_lock:
            self._sp_x = x
            self._sp_y = y
            self._sp_z = self._cruise_z

    # ── kecepatan horizontal aktual ───────────────────────────────────────────

    def _ground_speed(self) -> float:
        """Kecepatan horizontal aktual drone (m/s)."""
        return math.hypot(self._local_vx, self._local_vy)

    def _in_blocked_zone(self, x: float, y: float) -> bool:
        """
        Cek apakah koordinat (x, y) masuk ke dalam salah satu
        blocked zone yang sudah tercatat dari stuck recovery.
        Kalau ya, setpoint tidak boleh di-push ke sana.
        """
        for zone in self._blocked_zones:
            if math.hypot(x - zone["x"], y - zone["y"]) < zone["radius"]:
                return True
        return False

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

    # ── STOPPING phase helper ─────────────────────────────────────────────────

    def _wait_until_stopped(self) -> bool:
        """
        Freeze setpoint di posisi saat ini dan tunggu sampai kecepatan
        aktual drone < vel_stop_thr atau timeout.

        Mengembalikan True jika drone benar-benar berhenti,
        False jika timeout (tetap lanjut avoiding).
        """
        # Freeze setpoint — drone akan deselerasi sendiri ke titik ini.
        # Z selalu dari _cruise_z agar tidak drift saat hover.
        with self._sp_lock:
            freeze_x = self._sp_x
            freeze_y = self._sp_y
            freeze_z = self._cruise_z if self._cruise_z is not None else self._sp_z

        self.get_logger().info(
            f"[STOPPING] Obstacle terdeteksi — freeze setpoint "
            f"({freeze_x:.2f}, {freeze_y:.2f}), "
            f"tunggu drone berhenti (thr={self._vel_stop_thr} m/s)..."
        )

        t0 = time.time()
        while time.time() - t0 < self._stop_timeout:
            spd = self._ground_speed()
            self.get_logger().info(
                f"[STOPPING] speed={spd:.3f} m/s",
                throttle_duration_sec=0.5,
            )
            if spd < self._vel_stop_thr:
                elapsed = time.time() - t0
                self.get_logger().info(
                    f"[STOPPING] Drone diam ✓  speed={spd:.3f} m/s  "
                    f"t={elapsed:.1f}s → mulai AVOIDING"
                )
                return True
            # Pastikan setpoint tetap freeze selama menunggu
            self._set_sp(freeze_x, freeze_y, freeze_z)
            time.sleep(0.05)

        self.get_logger().warn(
            f"[STOPPING] Timeout {self._stop_timeout}s — "
            f"drone belum berhenti (speed={self._ground_speed():.3f} m/s), "
            "lanjut avoiding..."
        )
        return False

    # ── STUCK recovery ────────────────────────────────────────────────────────

    def _execute_stuck_recovery(self) -> None:
        """
        Dipanggil saat VFH tetap 'stop' selama stuck_timeout detik.

        Situasi yang ditangani — narrow corridor:
            Drone masuk ke celah antara dua obstacle (pohon, dinding).
            Dari posisi itu semua sektor FOV terblokir — kiri dan kanan
            sama-sama ada obstacle. Recovery fixed-distance tidak cukup
            karena drone masih di dalam corridor.

        Strategi: MUNDUR TERUS sampai VFH tidak lagi 'stop'.
            - Setiap langkah mundur sejauh stuck_backup_spd * dt
            - Setelah tiap batch kecil (0.5m), cek VFH:
                → kalau sudah tidak 'stop' → berhenti mundur
                → kalau masih 'stop' → lanjut mundur
            - Batas maksimum mundur = stuck_max_backup (default 4.0m)
              untuk mencegah drone mundur tak terbatas kalau stuck
              disebabkan hal lain
            - Setelah keluar corridor, catat posisi entry corridor
              sebagai blocked_zone agar tidak masuk lagi

        Z selalu dari _cruise_z selama recovery.
        """
        if self._cruise_z is None:
            return

        self.get_logger().warn("=" * 56)
        self.get_logger().warn("[STUCK] Narrow corridor detected — mulai recovery")
        self.get_logger().warn(
            f"[STUCK] Mundur sampai VFH clear  "
            f"@ {self._stuck_back_spd:.2f} m/s  "
            f"max={self._stuck_max_backup:.1f}m"
        )
        self.get_logger().warn("=" * 56)

        entry_x = self._sp_x   # posisi saat masuk corridor — akan di-blacklist
        entry_y = self._sp_y

        # Arah mundur: dari B ke posisi drone saat ini (menjauhi tujuan)
        B_x = self._goal_x
        B_y = 0.0
        dx  = entry_x - B_x
        dy  = entry_y - B_y
        dist_to_B = math.hypot(dx, dy)

        if dist_to_B > 0.1:
            back_ux = dx / dist_to_B
            back_uy = dy / dist_to_B
        else:
            back_ux = -1.0
            back_uy =  0.0

        step_dt      = 0.1
        step_size    = self._stuck_back_spd * step_dt
        total_backed = 0.0
        check_every  = 0.5   # meter — cek VFH setiap 0.5m mundur

        while total_backed < self._stuck_max_backup:

            # ── Mundur satu batch (check_every meter) ───────────────────────
            batch_steps = int(check_every / step_size)
            for i in range(batch_steps):
                new_x = self._sp_x + back_ux * step_size
                new_y = self._sp_y + back_uy * step_size
                # Izinkan X negatif saat mundur — drone start di x=0 dan
                # arah mundur adalah X negatif, clamp ke 0 membuat drone diam.
                new_x = max(-(self._stuck_max_backup + 2.0), new_x)
                new_y = max(-self._max_lateral, min(self._max_lateral, new_y))
                self._set_sp_xy(new_x, new_y)
                time.sleep(step_dt)

            total_backed += check_every
            self.get_logger().info(
                f"[STUCK] Mundur {total_backed:.1f}/{self._stuck_max_backup:.1f}m  "
                f"sp=({self._sp_x:.2f},{self._sp_y:.2f})  "
                f"actual=({self._local_x:.2f},{self._local_y:.2f})"
            )

            # ── Tunggu drone settle sebentar lalu cek VFH ───────────────────
            time.sleep(0.3)
            with self._vfh_lock:
                current_vfh = self._vfh_state
                vfh_age     = time.time() - self._last_vfh_t

            if vfh_age > 1.5:
                self.get_logger().warn("[STUCK] VFH stale — lanjut mundur...")
                continue

            if current_vfh != "stop":
                # Keluar dari corridor — catat posisi entry sebagai blocked zone
                self.get_logger().info(
                    f"[STUCK] ✓ VFH clear ({current_vfh}) setelah mundur "
                    f"{total_backed:.1f}m — keluar corridor"
                )
                # Blacklist posisi entry corridor dengan radius 1.0m
                # agar state machine tidak maju ke sana lagi
                self._blocked_zones.append({
                    "x":      entry_x,
                    "y":      entry_y,
                    "radius": max(1.0, total_backed * 0.6),
                })
                self.get_logger().info(
                    f"[STUCK] Blacklist corridor entry "
                    f"({entry_x:.2f},{entry_y:.2f}) "
                    f"r={self._blocked_zones[-1]['radius']:.1f}m  "
                    f"total zones={len(self._blocked_zones)}"
                )
                break

            self.get_logger().warn(
                f"[STUCK] VFH masih '{current_vfh}' setelah {total_backed:.1f}m "
                f"— lanjut mundur..."
            )

        else:
            self.get_logger().error(
                f"[STUCK] Mencapai batas mundur {self._stuck_max_backup}m "
                f"tapi VFH masih stop — kemungkinan obstacle bergerak atau "
                f"sensor issue. Tetap lanjut dari posisi ini."
            )

        # Tunggu berhenti setelah mundur
        self._wait_until_stopped()
        self.get_logger().info(
            f"[STUCK] Recovery selesai — "
            f"posisi baru sp=({self._sp_x:.2f},{self._sp_y:.2f})  "
            f"total mundur={total_backed:.2f}m"
        )

    # ── A→B mission loop ──────────────────────────────────────────────────────

    def _fly_a_to_b(self, ground_z: float) -> None:
        """
        Terbang A→B dengan state machine 3-fase:

            MOVE     — setpoint merayap ke B
            STOPPING — obstacle masuk, setpoint freeze, tunggu drone diam
            AVOIDING — drone diam, setpoint bergeser ikuti VFH steer
                       kembali ke MOVE saat VFH clear

        Ketinggian SELALU dari self._cruise_z — tidak ada variabel lokal Z
        di dalam method ini agar tidak ada kemungkinan Z drift.

        Koordinat ENU:
            steer_deg > 0 → kanan (-Y)
            steer_deg < 0 → kiri  (+Y)
        """
        if self._cruise_z is None:
            self.get_logger().error("[MISSION] _cruise_z belum di-set — abort")
            return

        B_x       = self._goal_x
        B_y       = 0.0
        step_dt   = 0.1
        step_size = self._fwd_speed * step_dt

        self.get_logger().info("=" * 62)
        self.get_logger().info(
            f"[MISSION] START A→B  B=({B_x:.1f}, {B_y:.1f})  "
            f"cruise_z={self._cruise_z:.3f}m  (FIXED)"
        )
        self.get_logger().info(f"[MISSION] Mode: STOP-BEFORE-AVOID")
        self.get_logger().info("=" * 62)

        t_start           = time.time()
        last_log_t        = 0.0
        phase             = _PHASE_MOVE
        prev_phase        = None
        stuck_since       = None
        blocked_skip_count = 0   # hitung berapa kali berturut setpoint di-skip blocked zone

        while True:

            # ── Cek apakah sudah tiba di B ──────────────────────────────────
            dist_to_B = math.hypot(self._sp_x - B_x, self._sp_y - B_y)
            if dist_to_B < self._arrive_dist:
                self.get_logger().info(
                    f"[MISSION] ✓ TIBA di B!  "
                    f"sp=({self._sp_x:.2f},{self._sp_y:.2f})  "
                    f"z_actual={self._local_z:.3f}m  cruise_z={self._cruise_z:.3f}m  "
                    f"z_err={abs(self._local_z - self._cruise_z):.3f}m  "
                    f"t={time.time()-t_start:.1f}s"
                )
                break

            # ── Baca VFH terbaru ─────────────────────────────────────────────
            with self._vfh_lock:
                vfh_state = self._vfh_state
                vfh_steer = self._vfh_steer
                vfh_obs   = self._vfh_obstacle
                vfh_age   = time.time() - self._last_vfh_t

            # VFH stale → anggap aman, move normal
            if vfh_age > 1.0:
                vfh_state = "move"
                vfh_steer = 0.0

            # ── Log transisi fase ────────────────────────────────────────────
            if phase != prev_phase:
                self.get_logger().info(
                    f"[PHASE] {prev_phase} → {phase}  "
                    f"vfh={vfh_state} obs={vfh_obs} steer={vfh_steer:.1f}°  "
                    f"z_actual={self._local_z:.3f}m"
                )
                prev_phase = phase

            # ════════════════════════════════════════════════════════════════
            # STATE MACHINE — semua _set_sp_xy, tidak ada Z lokal
            # ════════════════════════════════════════════════════════════════

            if phase == _PHASE_MOVE:
                if vfh_state in ("avoid", "stop"):
                    phase              = _PHASE_STOPPING
                    stuck_since        = None
                    blocked_skip_count = 0
                    self._wait_until_stopped()
                    phase = _PHASE_AVOIDING
                else:
                    stuck_since        = None
                    blocked_skip_count = 0
                    vfh_steer  = max(-40.0, min(40.0, vfh_steer))
                    dx         = B_x - self._sp_x
                    dy         = B_y - self._sp_y
                    angle_to_B = math.atan2(dy, dx)
                    eff_angle  = angle_to_B - math.radians(vfh_steer)

                    new_x = self._sp_x + step_size * math.cos(eff_angle)
                    new_y = self._sp_y + step_size * math.sin(eff_angle)
                    new_x = min(new_x, B_x)
                    new_y = max(-self._max_lateral, min(self._max_lateral, new_y))

                    if self._in_blocked_zone(new_x, new_y):
                        blocked_skip_count += 1
                        self.get_logger().warn(
                            f"[MOVE] Setpoint ({new_x:.2f},{new_y:.2f}) "
                            f"masuk blocked zone — skip ({blocked_skip_count})",
                            throttle_duration_sec=1.0,
                        )
                        # Deadlock: VFH bilang "move" tapi semua setpoint ke depan
                        # terblokir blocked zone. Hapus blacklist agar drone bisa lanjut.
                        if blocked_skip_count >= 20:
                            self.get_logger().warn(
                                f"[MOVE] Deadlock blocked zone — hapus {len(self._blocked_zones)} "
                                f"zona agar drone bisa lanjut"
                            )
                            self._blocked_zones.clear()
                            blocked_skip_count = 0
                    else:
                        blocked_skip_count = 0
                        self._set_sp_xy(new_x, new_y)

            elif phase == _PHASE_AVOIDING:
                if vfh_state == "move":
                    self.get_logger().info("[AVOIDING] Jalur bersih — kembali ke MOVE")
                    phase       = _PHASE_MOVE
                    stuck_since = None

                elif vfh_state == "stop":
                    if stuck_since is None:
                        stuck_since = time.time()
                        self.get_logger().warn(
                            f"[AVOIDING] VFH=STOP — mulai stuck timer "
                            f"(timeout={self._stuck_timeout}s)"
                        )
                    # Timer TIDAK di-reset oleh transisi singkat avoid→stop.
                    # Hanya di-reset saat VFH benar-benar "move" (jalur bersih).
                    elapsed_stop = time.time() - stuck_since
                    if elapsed_stop >= self._stuck_timeout:
                        self.get_logger().warn(
                            f"[AVOIDING] VFH=STOP selama {elapsed_stop:.1f}s → STUCK recovery"
                        )
                        phase = _PHASE_STUCK
                        self._execute_stuck_recovery()
                        phase       = _PHASE_AVOIDING
                        stuck_since = None
                    else:
                        self.get_logger().warn(
                            f"[AVOIDING] VFH=STOP  "
                            f"stuck_timer={elapsed_stop:.1f}/{self._stuck_timeout:.0f}s",
                            throttle_duration_sec=1.0,
                        )

                else:
                    # vfh_state == "avoid" — geser setpoint mengikuti VFH.
                    # stuck_since TIDAK di-reset di sini agar timer tidak
                    # terputus oleh fluktuasi singkat "stop"→"avoid"→"stop".
                    # Timer hanya di-reset saat VFH = "move" (jalur benar-benar bersih).
                    vfh_steer_clamped = max(-40.0, min(40.0, vfh_steer))
                    dx         = B_x - self._sp_x
                    dy         = B_y - self._sp_y
                    angle_to_B = math.atan2(dy, dx)
                    eff_angle  = angle_to_B - math.radians(vfh_steer_clamped)

                    avoid_step = step_size * 0.6
                    new_x = self._sp_x + avoid_step * math.cos(eff_angle)
                    new_y = self._sp_y + avoid_step * math.sin(eff_angle)
                    new_x = min(new_x, B_x)
                    new_y = max(-self._max_lateral, min(self._max_lateral, new_y))
                    self._set_sp_xy(new_x, new_y)

            # ── Periodic log ─────────────────────────────────────────────────
            now = time.time()
            if now - last_log_t >= 2.0:
                last_log_t = now
                z_err = self._local_z - self._cruise_z
                self.get_logger().info(
                    f"[MISSION] t={now-t_start:.0f}s | phase={phase} | "
                    f"sp=({self._sp_x:.2f},{self._sp_y:.2f},{self._sp_z:.3f}) | "
                    f"actual=({self._local_x:.2f},{self._local_y:.2f},{self._local_z:.3f}) | "
                    f"z_err={z_err:+.3f}m | "
                    f"spd={self._ground_speed():.2f} m/s | "
                    f"vfh={vfh_state} steer={vfh_steer:.1f}° obs={vfh_obs} | "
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

        # ── Tunggu EKF converge sebelum ambil ground_z ───────────────────────
        # Ini memastikan ground_z akurat sehingga takeoff_target_z = ground_z
        # + target_alt benar-benar di ketinggian yang diinginkan.
        ground_z = self._wait_ekf_stable()
        hold_x   = self._local_x
        hold_y   = self._local_y

        self.get_logger().info(
            f"[INIT] ground_z={ground_z:.3f}m  "
            f"target_alt={self._alt}m  "
            f"→ takeoff akan ke z={ground_z + self._alt:.3f}m"
        )

        # STEP 1: pre-stream setpoint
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
            self.get_logger().error("[ABORT] Gagal ARM.")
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
        takeoff_target_z = ground_z + self._alt
        self.get_logger().info(f"[TAKEOFF] Target z={takeoff_target_z:.3f}m")
        self._set_sp(hold_x, hold_y, takeoff_target_z)
        if not self._wait_altitude(takeoff_target_z, timeout=self._alt * 6 + 15):
            self.get_logger().warn("[TAKEOFF] Timeout, lanjut misi...")

        # ── Set cruise_z dari takeoff_target_z — deterministik ──────────────
        # Pakai takeoff_target_z (ground_z + target_alt yang sudah dihitung
        # dari EKF stabil), BUKAN dari _local_z aktual yang masih bisa
        # oscillating sedikit setelah climb.
        self._cruise_z = takeoff_target_z
        self.get_logger().info(
            f"[TAKEOFF] ✓  z_actual={self._local_z:.3f}m  "
            f"cruise_z LOCKED = {self._cruise_z:.3f}m  "
            f"(err={self._local_z - self._cruise_z:+.3f}m)"
        )

        self.get_logger().info("[HOVER] 3 detik sebelum misi dimulai...")
        time.sleep(3.0)

        # STEP 5: MISI A→B
        # Tidak perlu set Z di sini — _set_sp_xy di dalam _fly_a_to_b
        # akan selalu inject _cruise_z secara otomatis
        with self._sp_lock:
            self._sp_x = self._local_x
            self._sp_y = self._local_y
            self._sp_z = self._cruise_z
        self._fly_a_to_b(ground_z)

        self.get_logger().info("[B] Hover di titik B 3 detik...")
        time.sleep(3.0)

        # STEP 6: LAND
        # Reset cruise_z dulu agar _publish_setpoint tidak lagi enforce Z
        self._cruise_z = None
        self.get_logger().info("[LAND] Mendarat...")
        self._descend(self._sp_x, self._sp_y, ground_z)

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
        self.get_logger().info("  MISI SELESAI ✓  A→B dengan stop-before-avoid")
        self.get_logger().info(f"  Posisi akhir: ({self._local_x:.2f}, {self._local_y:.2f}, {self._local_z:.2f})")
        self.get_logger().info("=" * 62)
        rclpy.shutdown()


# ── entry point ───────────────────────────────────────────────────────────────

def main(args=None):
    rclpy.init(args=args)
    node = ControlCommandNode()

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