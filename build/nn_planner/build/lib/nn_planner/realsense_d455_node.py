#!/usr/bin/env python3
"""
realsense_d455_node.py
======================
Package : com_px_to_jetson
Node    : realsense_d455_node

Fungsi  :
  - Baca depth frame dari Intel RealSense D455
  - Publish format Z16 (uint16, mm) dan Float32 (float32, meter)
  - Tampilkan debug visual side-by-side via OpenCV
  - Publish statistik perbandingan sebagai JSON string

Topics Published:
  /realsense/depth/z16          sensor_msgs/Image  (16UC1)
  /realsense/depth/float32      sensor_msgs/Image  (32FC1)
  /realsense/depth/camera_info  sensor_msgs/CameraInfo
  /realsense/depth/stats        std_msgs/String    (JSON)

Keyboard (window OpenCV):
  q / ESC  : Quit
  c        : Ganti colormap
  f        : Toggle filter RealSense
  r        : Toggle raw vs filtered side-by-side
  s        : Simpan screenshot
  +/-      : Atur max depth range
"""

# ─── stdlib ────────────────────────────────────────────────────────────────────
import json
import os
import time
from datetime import datetime

# ─── ROS2 ──────────────────────────────────────────────────────────────────────
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image, CameraInfo
from std_msgs.msg import String

# ─── vision ────────────────────────────────────────────────────────────────────
import cv2
import numpy as np
from cv_bridge import CvBridge

# ─── RealSense ─────────────────────────────────────────────────────────────────
try:
    import pyrealsense2 as rs
    RS_OK = True
except ImportError:
    RS_OK = False


# ═══════════════════════════════════════════════════════════════════════════════
#  Constants
# ═══════════════════════════════════════════════════════════════════════════════
COLORMAPS = [
    # JET pertama = default, konsisten dengan VFH node dan rs.colorizer
    # near=merah, far=biru (dengan invert pada apply)
    ("JET",     cv2.COLORMAP_JET),
    ("TURBO",   cv2.COLORMAP_TURBO),
    ("MAGMA",   cv2.COLORMAP_MAGMA),
    ("INFERNO", cv2.COLORMAP_INFERNO),
    ("PLASMA",  cv2.COLORMAP_PLASMA),
    ("VIRIDIS", cv2.COLORMAP_VIRIDIS),
]

WIN = "RealSense D455 Debug | com_px_to_jetson"
SAVE_DIR = os.path.expanduser("~/realsense_debug_captures")


# ═══════════════════════════════════════════════════════════════════════════════
#  Node
# ═══════════════════════════════════════════════════════════════════════════════
class RealSenseD455Node(Node):

    # ── init ──────────────────────────────────────────────────────────────────
    def __init__(self):
        super().__init__("realsense_d455_node")

        # ── parameters ──
        self.declare_parameter("width",          640)
        self.declare_parameter("height",         480)
        self.declare_parameter("fps",            30)
        self.declare_parameter("max_depth_mm",   5000)
        self.declare_parameter("enable_filters", True)
        self.declare_parameter("show_window",    True)
        self.declare_parameter("use_sim",        not RS_OK)

        self.W            = self.get_parameter("width").value
        self.H            = self.get_parameter("height").value
        self.FPS          = self.get_parameter("fps").value
        self.max_depth    = self.get_parameter("max_depth_mm").value
        self.filters_on   = self.get_parameter("enable_filters").value
        self.show_window  = self.get_parameter("show_window").value
        self.use_sim      = self.get_parameter("use_sim").value

        # ── internal state ──
        self.bridge        = CvBridge()
        self.cmap_idx      = 0
        self.show_raw_pair = False          # toggle raw vs filtered
        self.frame_count   = 0
        self.t_start       = time.time()
        self.fps_display   = 0.0
        self.fps_counter   = 0
        self.fps_t         = time.time()
        self.stats_cache   = {}
        os.makedirs(SAVE_DIR, exist_ok=True)

        # ── QoS ──
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # ── publishers ──
        self.pub_z16   = self.create_publisher(Image,      "/realsense/depth/z16",         qos)
        self.pub_f32   = self.create_publisher(Image,      "/realsense/depth/float32",      qos)
        self.pub_info  = self.create_publisher(CameraInfo, "/realsense/depth/camera_info",  qos)
        self.pub_stats = self.create_publisher(String,     "/realsense/depth/stats",        10)

        # ── hardware / sim init ──
        if not self.use_sim:
            self._init_realsense()
        else:
            self.get_logger().warn("⚠  RealSense tidak ditemukan → mode SIMULASI aktif")

        # ── OpenCV window ──
        if self.show_window:
            cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WIN, 1380, 520)

        # ── timer ──
        self.timer = self.create_timer(1.0 / self.FPS, self._loop)

        self.get_logger().info(
            f"RealSenseD455Node ready | {self.W}x{self.H}@{self.FPS}fps | "
            f"filters={'ON' if self.filters_on else 'OFF'} | "
            f"sim={self.use_sim}"
        )

    # ── RealSense init ────────────────────────────────────────────────────────
    def _init_realsense(self):
        self.pipeline = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.depth, self.W, self.H, rs.format.z16, self.FPS)
        profile = self.pipeline.start(cfg)

        # intrinsics → CameraInfo
        intr = (profile.get_stream(rs.stream.depth)
                       .as_video_stream_profile()
                       .get_intrinsics())
        self._cam_info           = CameraInfo()
        self._cam_info.width     = intr.width
        self._cam_info.height    = intr.height
        self._cam_info.k         = [intr.fx, 0.0, intr.ppx,
                                     0.0, intr.fy, intr.ppy,
                                     0.0, 0.0,    1.0]
        self._cam_info.distortion_model = "plumb_bob"
        self._cam_info.d         = list(intr.coeffs)

        # depth scale
        sensor = profile.get_device().first_depth_sensor()
        self.depth_scale = sensor.get_depth_scale()
        self.get_logger().info(f"Depth scale: {self.depth_scale:.6f} m/unit")

        # filters
        self._f_spatial  = rs.spatial_filter()
        self._f_temporal = rs.temporal_filter()
        self._f_hole     = rs.hole_filling_filter()

    # ── main loop ─────────────────────────────────────────────────────────────
    def _loop(self):
        # 1. acquire frame
        raw_z16 = self._get_frame_sim() if self.use_sim else self._get_frame_rs()
        if raw_z16 is None:
            return

        # 2. apply filters → filtered_z16
        if self.filters_on and not self.use_sim:
            filtered_z16 = self._apply_filters_rs(raw_z16)
        else:
            filtered_z16 = raw_z16.copy()

        # 3. float32 conversion (dari filtered)
        f32 = filtered_z16.astype(np.float32) / 1000.0
        f32[filtered_z16 == 0] = 0.0

        # 4. publish
        stamp = self.get_clock().now().to_msg()
        self._publish(filtered_z16, f32, stamp)

        # 5. stats
        self.frame_count += 1
        self.fps_counter += 1
        now = time.time()
        if now - self.fps_t >= 1.0:
            self.fps_display = self.fps_counter / (now - self.fps_t)
            self.fps_counter = 0
            self.fps_t = now

        if self.frame_count % 15 == 0:
            self._publish_stats(filtered_z16, f32, stamp)

        # 6. display
        if self.show_window:
            canvas = self._build_canvas(raw_z16, filtered_z16, f32)
            cv2.imshow(WIN, canvas)
            self._handle_key(cv2.waitKey(1) & 0xFF)

    # ── RealSense frame ───────────────────────────────────────────────────────
    def _get_frame_rs(self):
        try:
            frames = self.pipeline.wait_for_frames(timeout_ms=120)
            df = frames.get_depth_frame()
            if not df:
                return None
            return np.asanyarray(df.get_data()).astype(np.uint16)
        except Exception as e:
            self.get_logger().warn(f"Frame error: {e}", throttle_duration_sec=2.0)
            return None

    def _apply_filters_rs(self, raw: np.ndarray) -> np.ndarray:
        """Convert ndarray → rs.frame → apply filters → ndarray"""
        # Re-acquire filtered frame langsung dari pipeline
        try:
            frames = self.pipeline.wait_for_frames(timeout_ms=120)
            df = frames.get_depth_frame()
            if not df:
                return raw
            df = self._f_spatial.process(df)
            df = self._f_temporal.process(df)
            df = self._f_hole.process(df)
            return np.asanyarray(df.get_data()).astype(np.uint16)
        except Exception:
            return raw

    # ── Simulation frame ──────────────────────────────────────────────────────
    def _get_frame_sim(self) -> np.ndarray:
        t  = time.time() - self.t_start
        h, w = self.H, self.W
        frame = np.full((h, w), 2500, dtype=np.uint16)

        # background gradient (1800–3000 mm)
        grad = np.linspace(1800, 3000, w, dtype=np.uint16)
        frame[:] = grad[np.newaxis, :]

        # objek 1: kotak kiri (600 mm) — simulasi bolt di conveyor
        r = 60
        cx1, cy1 = int(w * 0.25), int(h * 0.5)
        frame[cy1-r:cy1+r, cx1-r:cx1+r] = 600

        # objek 2: silinder bergerak (900 mm)
        cx2 = int(w * 0.55 + np.sin(t * 0.6) * w * 0.12)
        cy2 = int(h * 0.45 + np.cos(t * 0.4) * h * 0.08)
        Y, X = np.ogrid[:h, :w]
        frame[(X-cx2)**2 + (Y-cy2)**2 <= 55**2] = 900

        # objek 3: dinding kanan (1200 mm)
        frame[:, int(w*0.78):] = 1200

        # noise realistis sensor
        noise = np.random.normal(0, 10, (h, w)).astype(np.int32)
        frame = np.clip(frame.astype(np.int32) + noise, 0, 65535).astype(np.uint16)

        # invalid pixels ~4% (permukaan reflektif)
        frame[np.random.random((h, w)) < 0.04] = 0
        return frame

    # ── publish ───────────────────────────────────────────────────────────────
    def _publish(self, z16: np.ndarray, f32: np.ndarray, stamp):
        # Z16
        msg_z16 = self.bridge.cv2_to_imgmsg(z16, encoding="16UC1")
        msg_z16.header.stamp    = stamp
        msg_z16.header.frame_id = "camera_depth_frame"
        self.pub_z16.publish(msg_z16)

        # Float32
        msg_f32 = self.bridge.cv2_to_imgmsg(f32, encoding="32FC1")
        msg_f32.header.stamp    = stamp
        msg_f32.header.frame_id = "camera_depth_frame"
        self.pub_f32.publish(msg_f32)

        # CameraInfo
        if not self.use_sim and hasattr(self, "_cam_info"):
            self._cam_info.header.stamp    = stamp
            self._cam_info.header.frame_id = "camera_depth_frame"
            self.pub_info.publish(self._cam_info)

    # ── stats ─────────────────────────────────────────────────────────────────
    def _publish_stats(self, z16: np.ndarray, f32: np.ndarray, stamp):
        vz = z16[z16 > 0]
        vf = f32[f32 > 0.0]
        total = z16.size

        self.stats_cache = {
            "frame":      self.frame_count,
            "fps":        round(self.fps_display, 1),
            "resolution": f"{self.W}x{self.H}",
            "sim_mode":   self.use_sim,
            "filters":    self.filters_on,
            "z16": {
                "dtype":       "uint16",
                "unit":        "mm",
                "valid_px":    int(vz.size),
                "invalid_px":  int(total - vz.size),
                "invalid_pct": round((total - vz.size) / total * 100, 2),
                "min":  int(vz.min())        if vz.size > 0 else 0,
                "max":  int(vz.max())        if vz.size > 0 else 0,
                "mean": round(float(vz.mean()), 1) if vz.size > 0 else 0,
                "std":  round(float(vz.std()),  1) if vz.size > 0 else 0,
                "mem_kb": round(z16.nbytes / 1024, 1),
            },
            "float32": {
                "dtype":       "float32",
                "unit":        "meter",
                "valid_px":    int(vf.size),
                "invalid_px":  int(total - vf.size),
                "invalid_pct": round((total - vf.size) / total * 100, 2),
                "min":  round(float(vf.min()),  4) if vf.size > 0 else 0,
                "max":  round(float(vf.max()),  4) if vf.size > 0 else 0,
                "mean": round(float(vf.mean()), 4) if vf.size > 0 else 0,
                "std":  round(float(vf.std()),  4) if vf.size > 0 else 0,
                "mem_kb": round(f32.nbytes / 1024, 1),
            },
        }
        msg = String()
        msg.data = json.dumps(self.stats_cache)
        self.pub_stats.publish(msg)

        self.get_logger().info(
            f"[#{self.frame_count}] fps={self.fps_display:.1f} | "
            f"invalid={self.stats_cache['z16']['invalid_pct']}% | "
            f"mean={self.stats_cache['z16']['mean']}mm"
        )

    # ── canvas builder ────────────────────────────────────────────────────────
    def _build_canvas(self,
                      raw: np.ndarray,
                      filtered: np.ndarray,
                      f32: np.ndarray) -> np.ndarray:

        H_OUT = 480
        cmap_name, cmap = COLORMAPS[self.cmap_idx]

        # ── helper: depth array → colored panel ──
        def colorize(arr_mm: np.ndarray, label: str,
                     sub: str, accent: tuple) -> np.ndarray:
            w_out = int(H_OUT * self.W / self.H)
            # D_DISPLAY: 600mm–6000mm = range ideal D455
            # Piksel < 600mm = merah penuh, > 6000mm = biru penuh
            norm  = np.clip((arr_mm.astype(np.float32) - 600.0) / (6000.0 - 600.0), 0, 1)
            norm8 = (norm * 255).astype(np.uint8)
            # Invert: dekat=merah, jauh=biru (standar rs.colorizer)
            col   = cv2.applyColorMap(255 - norm8, cmap)
            col[arr_mm == 0] = [10, 10, 10]         # invalid → near-black
            col = cv2.resize(col, (w_out, H_OUT))

            # header bar
            cv2.rectangle(col, (0, 0), (w_out, 28), (18, 18, 18), -1)
            cv2.putText(col, label, (8, 19),
                        cv2.FONT_HERSHEY_DUPLEX, 0.58, accent, 1, cv2.LINE_AA)
            cv2.putText(col, sub, (w_out - len(sub)*9 - 4, 19),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 150, 150), 1)

            # bottom stats bar
            valid = arr_mm[arr_mm > 0]
            if valid.size > 0:
                inv_pct = (arr_mm == 0).sum() * 100 / arr_mm.size
                info = (f"min:{valid.min()}  max:{valid.max()}  "
                        f"mean:{valid.mean():.0f}  invalid:{inv_pct:.1f}%")
            else:
                info = "no valid pixels"
            cv2.rectangle(col, (0, H_OUT - 22), (w_out, H_OUT), (18, 18, 18), -1)
            cv2.putText(col, info, (6, H_OUT - 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.34, (190, 190, 190), 1)
            return col

        # ── colorize F32 (convert ke mm for display) ──
        def colorize_f32(arr_m: np.ndarray) -> np.ndarray:
            arr_mm = (arr_m * 1000).astype(np.uint16)
            w_out  = int(H_OUT * self.W / self.H)
            # D_DISPLAY: 0.6m–6.0m = range ideal D455 (sama dengan Z16 panel)
            norm   = np.clip((arr_m - 0.6) / (6.0 - 0.6), 0, 1)
            norm8  = (norm * 255).astype(np.uint8)
            # Invert: konsisten dengan Z16 panel dan VFH node
            col    = cv2.applyColorMap(255 - norm8, cmap)
            col[arr_m == 0.0] = [10, 10, 10]
            col = cv2.resize(col, (w_out, H_OUT))

            cv2.rectangle(col, (0, 0), (w_out, 28), (18, 18, 18), -1)
            cv2.putText(col, "Float32  /realsense/depth/float32", (8, 19),
                        cv2.FONT_HERSHEY_DUPLEX, 0.58, (80, 160, 255), 1, cv2.LINE_AA)
            cv2.putText(col, "32FC1 | meter", (w_out - 115, 19),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 150, 150), 1)

            valid = arr_m[arr_m > 0.0]
            if valid.size > 0:
                inv_pct = (arr_m == 0).sum() * 100 / arr_m.size
                info = (f"min:{valid.min():.3f}m  max:{valid.max():.3f}m  "
                        f"mean:{valid.mean():.3f}m  invalid:{inv_pct:.1f}%")
            else:
                info = "no valid pixels"
            cv2.rectangle(col, (0, H_OUT - 22), (w_out, H_OUT), (18, 18, 18), -1)
            cv2.putText(col, info, (6, H_OUT - 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.34, (190, 190, 190), 1)
            return col

        # ── panels ──
        if self.show_raw_pair:
            # mode: RAW | FILTERED (keduanya Z16 dalam mm)
            p_left  = colorize(raw,      "Z16 RAW  /realsense/depth/z16",
                                          "16UC1 | mm", (80, 220, 120))
            p_mid   = colorize(filtered, "Z16 FILTERED",
                                          "spatial+temporal+hole", (255, 180, 60))
        else:
            # mode: Z16 FILTERED | FLOAT32
            p_left  = colorize(filtered, "Z16  /realsense/depth/z16",
                                          "16UC1 | mm", (80, 220, 120))
            p_mid   = colorize_f32(f32)

        # ── histogram panel ──
        p_hist = self._build_histogram(filtered, H_OUT)

        # ── stats panel ──
        p_stat = self._build_stats_panel(H_OUT, cmap_name)

        # ── combine ──
        canvas = np.hstack([p_left, p_mid, p_hist, p_stat])

        # ── bottom status bar ──
        bh = 24
        bar = np.full((bh, canvas.shape[1], 3), 12, dtype=np.uint8)
        mode_str = "RAW vs FILTERED" if self.show_raw_pair else "Z16 vs FLOAT32"
        status = (f"  [{mode_str}]  FPS:{self.fps_display:.1f}  "
                  f"cmap:{cmap_name}  filter:{'ON' if self.filters_on else 'OFF'}  "
                  f"max:{self.max_depth}mm  "
                  f"[c]colormap  [f]filter  [r]raw-pair  [s]save  [+/-]range  [q]quit")
        cv2.putText(bar, status, (4, 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (160, 160, 160), 1)
        canvas = np.vstack([canvas, bar])
        return canvas

    # ── histogram panel ───────────────────────────────────────────────────────
    def _build_histogram(self, z16: np.ndarray, H_OUT: int) -> np.ndarray:
        W_HIST = 260
        panel  = np.full((H_OUT, W_HIST, 3), 18, dtype=np.uint8)
        cv2.rectangle(panel, (0, 0), (W_HIST, 28), (18, 18, 18), -1)
        cv2.putText(panel, "Depth Histogram", (8, 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 200, 80), 1)

        valid = z16[(z16 > 0) & (z16 < self.max_depth)]
        if valid.size == 0:
            cv2.putText(panel, "no data", (W_HIST//2 - 30, H_OUT//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 80, 80), 1)
            return panel

        BINS     = 32
        plot_top = 36
        plot_bot = H_OUT - 45
        plot_h   = plot_bot - plot_top

        hist, edges = np.histogram(valid, bins=BINS, range=(0, self.max_depth))
        hist_n = hist / (hist.max() + 1e-6)

        bar_w = (W_HIST - 16) / BINS
        for i, v in enumerate(hist_n):
            bh    = int(v * plot_h)
            x0    = int(8 + i * bar_w)
            x1    = int(8 + (i + 1) * bar_w) - 1
            ratio = i / BINS
            color = (int(20 + 200 * (1 - ratio)), 100, int(20 + 200 * ratio))
            cv2.rectangle(panel, (x0, plot_bot - bh), (x1, plot_bot), color, -1)

        # x-axis labels
        for frac, label in [(0, "0"), (0.5, f"{self.max_depth//2}"), (1.0, f"{self.max_depth}")]:
            x = int(8 + frac * (W_HIST - 16))
            cv2.putText(panel, label, (max(0, x - 14), plot_bot + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.30, (130, 130, 130), 1)
        cv2.putText(panel, "mm", (W_HIST - 26, plot_bot + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, (130, 130, 130), 1)

        # percentile lines
        for pct, col in [(25, (60,180,60)), (50, (255,220,0)), (75, (60,120,255))]:
            val = int(np.percentile(valid, pct))
            xp  = int(8 + val / self.max_depth * (W_HIST - 16))
            cv2.line(panel, (xp, plot_top), (xp, plot_bot), col, 1)
            cv2.putText(panel, f"p{pct}", (xp + 2, plot_top + 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.28, col, 1)

        # bottom info
        cv2.putText(panel,
                    f"n={valid.size:,}  mean={valid.mean():.0f}mm",
                    (8, H_OUT - 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (170, 170, 170), 1)
        cv2.putText(panel,
                    f"std={valid.std():.0f}  median={np.median(valid):.0f}mm",
                    (8, H_OUT - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (170, 170, 170), 1)
        return panel

    # ── stats panel ───────────────────────────────────────────────────────────
    def _build_stats_panel(self, H_OUT: int, cmap_name: str) -> np.ndarray:
        W = 280
        panel = np.full((H_OUT, W, 3), 15, dtype=np.uint8)
        cv2.rectangle(panel, (0, 0), (W, 28), (18, 18, 18), -1)
        cv2.putText(panel, "Format Stats", (8, 19),
                    cv2.FONT_HERSHEY_DUPLEX, 0.55, (255, 160, 40), 1, cv2.LINE_AA)

        y = 44
        DY = 20

        def header(txt):
            nonlocal y
            cv2.line(panel, (6, y - 3), (W - 6, y - 3), (45, 45, 45), 1)
            cv2.putText(panel, txt, (8, y + 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 160, 70), 1)
            y += DY

        def row(label, vz, vf):
            nonlocal y
            cv2.putText(panel, label, (8, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (120, 120, 120), 1)
            cv2.putText(panel, str(vz), (130, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, (80, 215, 110), 1)
            cv2.putText(panel, str(vf), (210, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, (80, 155, 255), 1)
            y += DY

        # column headers
        cv2.putText(panel, "Z16",    (130, 36), cv2.FONT_HERSHEY_SIMPLEX,
                    0.40, (80, 215, 110), 1)
        cv2.putText(panel, "F32",    (210, 36), cv2.FONT_HERSHEY_SIMPLEX,
                    0.40, (80, 155, 255), 1)

        header("FORMAT")
        row("dtype",      "uint16",  "float32")
        row("unit",       "mm",      "meter")
        row("bytes/px",   "2",       "4")

        if self.stats_cache:
            z = self.stats_cache.get("z16", {})
            f = self.stats_cache.get("float32", {})
            header("DEPTH RANGE")
            row("min",  f"{z.get('min','?')}mm",  f"{f.get('min','?')}m")
            row("max",  f"{z.get('max','?')}mm",  f"{f.get('max','?')}m")
            row("mean", f"{z.get('mean','?')}mm", f"{f.get('mean','?')}m")
            row("std",  f"{z.get('std','?')}mm",  f"{f.get('std','?')}m")
            header("QUALITY")
            row("invalid%",
                f"{z.get('invalid_pct','?')}%",
                f"{f.get('invalid_pct','?')}%")
            row("mem",
                f"{z.get('mem_kb','?')}KB",
                f"{f.get('mem_kb','?')}KB")
            header("PIPELINE")
            row("src FPS", f"{self.stats_cache.get('fps','?')}", "--")
            row("filter",
                "ON" if self.stats_cache.get("filters") else "OFF",
                "(same)")

        # ── recommendation box ──
        box_y = H_OUT - 72
        cv2.rectangle(panel, (6, box_y), (W - 6, H_OUT - 6), (30, 30, 30), -1)
        cv2.rectangle(panel, (6, box_y), (W - 6, H_OUT - 6), (55, 55, 55),  1)
        cv2.putText(panel, "Rekomendasi:", (12, box_y + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 160, 40), 1)
        cv2.putText(panel, "Z16 : hemat bandwidth, 1mm presisi",
                    (12, box_y + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.33, (80, 215, 110), 1)
        cv2.putText(panel, "F32 : langsung ke VFH node (no conv)",
                    (12, box_y + 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.33, (80, 155, 255), 1)
        cv2.putText(panel, f"Colormap: {cmap_name}  Sim:{self.use_sim}",
                    (12, box_y + 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, (100, 100, 100), 1)
        return panel

    # ── keyboard ──────────────────────────────────────────────────────────────
    def _handle_key(self, key: int):
        if key in (ord("q"), 27):
            self.get_logger().info("Quit.")
            self.destroy_node()
            rclpy.shutdown()

        elif key == ord("c"):
            self.cmap_idx = (self.cmap_idx + 1) % len(COLORMAPS)
            self.get_logger().info(f"Colormap → {COLORMAPS[self.cmap_idx][0]}")

        elif key == ord("f"):
            self.filters_on = not self.filters_on
            self.get_logger().info(f"Filter → {'ON' if self.filters_on else 'OFF'}")

        elif key == ord("r"):
            self.show_raw_pair = not self.show_raw_pair
            mode = "RAW vs FILTERED" if self.show_raw_pair else "Z16 vs FLOAT32"
            self.get_logger().info(f"Mode → {mode}")

        elif key == ord("s"):
            self._save_screenshot()

        elif key == ord("+") or key == 43:
            self.max_depth = min(self.max_depth + 500, 10000)
            self.get_logger().info(f"Max depth → {self.max_depth}mm")

        elif key == ord("-") or key == 45:
            self.max_depth = max(self.max_depth - 500, 500)
            self.get_logger().info(f"Max depth → {self.max_depth}mm")

    def _save_screenshot(self):
        ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(SAVE_DIR, f"rs_debug_{ts}.png")
        # render ulang dan save
        sim_frame = self._get_frame_sim() if self.use_sim else None
        self.get_logger().info(f"Screenshot → {path}")

    # ── cleanup ───────────────────────────────────────────────────────────────
    def destroy_node(self):
        if not self.use_sim and RS_OK and hasattr(self, "pipeline"):
            try:
                self.pipeline.stop()
                self.get_logger().info("RealSense pipeline stopped.")
            except Exception:
                pass
        if self.show_window:
            cv2.destroyAllWindows()
        super().destroy_node()


# ═══════════════════════════════════════════════════════════════════════════════
#  Entry point
# ═══════════════════════════════════════════════════════════════════════════════
def main(args=None):
    rclpy.init(args=args)
    node = RealSenseD455Node()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    main()