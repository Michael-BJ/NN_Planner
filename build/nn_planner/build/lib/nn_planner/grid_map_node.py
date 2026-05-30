#!/usr/bin/env python3
"""
grid_map_node.py  (v5 — dynamic origin dari home position drone)
================================================================
Perubahan dari v4:
  - Origin grid tidak lagi hardcoded
  - Origin ditetapkan SATU KALI saat /px4/sensors pertama masuk
  - ox = home_x (posisi drone saat node pertama aktif)
  - oy = home_y - (map_height / 2)  → drone selalu di tengah Y
  - Ini memastikan koordinat grid selaras dengan frame ENU MAVROS
  - Drone spawn di manapun di Gazebo, grid selalu benar

Konsep koordinat:
  MAVROS ENU local frame:
    - x+ = East (arah maju drone)
    - y+ = North
    - z+ = Up
    - Origin = posisi drone saat arming pertama (home position)

  Grid map:
    - row = indeks Y (meningkat ke utara)
    - col = indeks X (meningkat ke timur)
    - origin (ox, oy) = pojok kiri-bawah grid dalam frame ENU
    - ox = home_x        → drone ada di kolom 0 (kiri grid)
    - oy = home_y - H/2  → drone ada di baris tengah grid

Topics:
  Sub : /realsense/depth/float32   (sensor_msgs/Image, 32FC1, meter)
        /px4/sensors               (std_msgs/String, JSON)
  Pub : /grid_map                  (std_msgs/String, JSON)
        /grid_map/image            (sensor_msgs/Image, BGR)
        /grid_map/frontiers        (std_msgs/String, JSON)
"""

import json
import math

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy,
)
from sensor_msgs.msg import Image
from std_msgs.msg import String

_DEPTH_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
    durability=DurabilityPolicy.VOLATILE,
)


class GridMapNode(Node):

    def __init__(self):
        super().__init__("grid_map_node")

        # ── parameter ────────────────────────────────────────────────────
        self.declare_parameter("cell_size",        0.2)
        self.declare_parameter("map_width",       50.0)   # meter arah X
        self.declare_parameter("map_height",      30.0)   # meter arah Y
        self.declare_parameter("hfov_deg",        88.0)
        self.declare_parameter("vfov_deg",        58.0)
        self.declare_parameter("d_min",            0.3)
        self.declare_parameter("d_max",            4.0)
        self.declare_parameter("z_band",           1.5)
        self.declare_parameter("hit_inc",          0.12)
        self.declare_parameter("decay_rate",       0.995)
        self.declare_parameter("occ_threshold",    0.50)
        self.declare_parameter("frontier_min_size", 3)

        self._cell   = self.get_parameter("cell_size").value
        self._map_w  = self.get_parameter("map_width").value
        self._map_h  = self.get_parameter("map_height").value
        self._hfov   = math.radians(self.get_parameter("hfov_deg").value)
        self._vfov   = math.radians(self.get_parameter("vfov_deg").value)
        self._d_min  = self.get_parameter("d_min").value
        self._d_max  = self.get_parameter("d_max").value
        self._z_band = self.get_parameter("z_band").value
        self._hit    = self.get_parameter("hit_inc").value
        self._decay  = self.get_parameter("decay_rate").value
        self._occ    = self.get_parameter("occ_threshold").value
        self._fr_min = self.get_parameter("frontier_min_size").value

        self._cols = int(math.ceil(self._map_w / self._cell))
        self._rows = int(math.ceil(self._map_h / self._cell))

        # ── Origin grid: DINAMIS, diset saat sensor pertama masuk ────────
        # Tidak hardcoded — ditentukan dari posisi home drone
        self._ox:          float = 0.0
        self._oy:          float = 0.0
        self._origin_set:  bool  = False   # flag: belum dapat home position

        # ── Drone pose ────────────────────────────────────────────────────
        self._drone_x   = 0.0
        self._drone_y   = 0.0
        self._drone_z   = 0.0
        self._drone_yaw = 0.0

        # ── Grid arrays ───────────────────────────────────────────────────
        self._grid_prob    = np.zeros(
            (self._rows, self._cols), dtype=np.float32
        )
        self._grid_known   = np.zeros(
            (self._rows, self._cols), dtype=np.uint8
        )
        self._grid_visited = np.zeros(
            (self._rows, self._cols), dtype=np.uint8
        )

        self._bridge      = CvBridge()
        self._frame_count = 0

        # ── sub/pub ──────────────────────────────────────────────────────
        self.create_subscription(
            Image, "/realsense/depth/float32",
            self._cb_depth, _DEPTH_QOS
        )
        self.create_subscription(
            String, "/px4/sensors", self._cb_sensors, 10
        )
        self._pub_grid      = self.create_publisher(
            String, "/grid_map",           10
        )
        self._pub_visual    = self.create_publisher(
            Image,  "/grid_map/image",     _DEPTH_QOS
        )
        self._pub_frontiers = self.create_publisher(
            String, "/grid_map/frontiers", 10
        )

        self.create_timer(1.0, self._decay_grid)
        self.create_timer(2.0, self._publish_frontiers)

        self.get_logger().info(
            f"GridMapNode v5 aktif | "
            f"grid={self._cols}x{self._rows} cells | "
            f"map={self._map_w}x{self._map_h}m | "
            f"menunggu /px4/sensors untuk set origin..."
        )

    # ── koordinat helpers ─────────────────────────────────────────────────

    def world_to_cell(self, x: float, y: float):
        col = int((x - self._ox) / self._cell)
        row = int((y - self._oy) / self._cell)
        return row, col

    def cell_to_world(self, row: int, col: int):
        x = col * self._cell + self._ox + self._cell / 2
        y = row * self._cell + self._oy + self._cell / 2
        return x, y

    def in_bounds(self, row: int, col: int) -> bool:
        return 0 <= row < self._rows and 0 <= col < self._cols

    # ── callbacks ─────────────────────────────────────────────────────────

    def _cb_sensors(self, msg: String):
        try:
            d = json.loads(msg.data)
            self._drone_x   = d.get("local_x",  self._drone_x)
            self._drone_y   = d.get("local_y",  self._drone_y)
            self._drone_z   = d.get("local_z",  self._drone_z)
            self._drone_yaw = d.get("yaw",       self._drone_yaw)
        except Exception:
            return

        # ── Set origin SATU KALI dari posisi home drone ───────────────
        # Hanya diset ketika data valid (drone sudah connect ke MAVROS)
        if not self._origin_set:
            connected = False
            try:
                raw = json.loads(msg.data)
                connected = raw.get("connected", False)
            except Exception:
                pass

            if connected:
                # ox: drone di col=0 (kiri grid) → misi ke arah +X
                # oy: drone di baris tengah → bisa menyimpang ±Y
                self._ox = self._drone_x
                self._oy = self._drone_y - (self._map_h / 2.0)
                self._origin_set = True
                self.get_logger().info(
                    f"[GridMap] Origin DITETAPKAN dari home drone: "
                    f"ox={self._ox:.3f}  oy={self._oy:.3f} | "
                    f"home drone: ({self._drone_x:.3f},{self._drone_y:.3f})"
                )

        if not self._origin_set:
            return

        # Tandai posisi drone sebagai visited + known
        r, c = self.world_to_cell(self._drone_x, self._drone_y)
        if self.in_bounds(r, c):
            self._grid_visited[r, c] = 1
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    nr, nc = r + dr, c + dc
                    if self.in_bounds(nr, nc):
                        self._grid_known[nr, nc] = 1

    def _cb_depth(self, msg: Image):
        if not self._origin_set:
            return

        try:
            depth = self._bridge.imgmsg_to_cv2(
                msg, desired_encoding="32FC1"
            )
        except Exception as e:
            self.get_logger().warn(
                f"cv_bridge: {e}", throttle_duration_sec=2.0
            )
            return

        self._update_grid(depth)
        self._frame_count += 1

        if self._frame_count % 3 == 0:
            self._publish_grid()
            self._publish_visual()

    # ── grid update ────────────────────────────────────────────────────────

    def _update_grid(self, depth: np.ndarray):
        """
        Proyeksikan depth pixels ke koordinat ENU global.
        Origin grid sudah selaras dengan home drone → koordinat konsisten.
        """
        h, w = depth.shape

        step  = 4
        u_idx = np.arange(0, w, step, dtype=np.float32)
        v_idx = np.arange(0, h, step, dtype=np.float32)
        uu, vv = np.meshgrid(u_idx, v_idx)

        d_raw  = depth[vv.astype(int), uu.astype(int)]
        valid  = (
            np.isfinite(d_raw)
            & (d_raw > self._d_min)
            & (d_raw < self._d_max)
        )

        d_v = d_raw[valid]
        if d_v.size == 0:
            return

        u_v = uu[valid]
        v_v = vv[valid]

        ah  = (u_v / w - 0.5) * self._hfov
        av  = (0.5 - v_v / h) * self._vfov
        yaw = self._drone_yaw

        # Posisi obstacle dalam frame ENU global
        x_abs = self._drone_x + d_v * np.cos(av) * np.cos(ah + yaw)
        y_abs = self._drone_y + d_v * np.cos(av) * np.sin(ah + yaw)
        z_abs = self._drone_z + d_v * np.sin(av)

        # Filter ketinggian ±z_band dari drone
        z_ok  = np.abs(z_abs - self._drone_z) < self._z_band
        x_abs = x_abs[z_ok]
        y_abs = y_abs[z_ok]
        if x_abs.size == 0:
            return

        # Konversi ke cell dengan origin yang sudah selaras
        col = ((x_abs - self._ox) / self._cell).astype(int)
        row = ((y_abs - self._oy) / self._cell).astype(int)

        ok  = (
            (col >= 0) & (col < self._cols)
            & (row >= 0) & (row < self._rows)
        )
        col = col[ok]
        row = row[ok]

        np.add.at(self._grid_prob, (row, col), self._hit)
        np.clip(self._grid_prob, 0.0, 0.95, out=self._grid_prob)
        self._grid_known[row, col] = 1

    def _decay_grid(self):
        """Decay sangat lambat — hanya untuk obstacle bergerak."""
        if not self._origin_set:
            return
        self._grid_prob *= self._decay
        self._grid_prob[self._grid_prob < 0.02] = 0.0

    # ── frontier detection ────────────────────────────────────────────────

    def _find_frontiers(self) -> list:
        """
        Frontier = cell known+free yang punya tetangga unknown.
        Diurutkan dari terbesar (paling menarik untuk dijelajahi).
        """
        if not self._origin_set:
            return []

        binary     = (self._grid_prob >= self._occ).astype(np.uint8)
        known      = self._grid_known
        free_known = (known == 1) & (binary == 0)

        frontier_mask = np.zeros(
            (self._rows, self._cols), dtype=bool
        )
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            shifted_unk = np.roll(known == 0, (dr, dc), axis=(0,1))
            frontier_mask |= (free_known & shifted_unk)

        frontier_u8 = frontier_mask.astype(np.uint8) * 255
        n_labels, labels = cv2.connectedComponents(frontier_u8)

        frontiers = []
        for label in range(1, n_labels):
            cells = np.where(labels == label)
            size  = len(cells[0])
            if size < self._fr_min:
                continue
            mean_r = int(np.mean(cells[0]))
            mean_c = int(np.mean(cells[1]))
            cx, cy = self.cell_to_world(mean_r, mean_c)
            frontiers.append({
                "x":    round(cx, 2),
                "y":    round(cy, 2),
                "size": size,
                "row":  mean_r,
                "col":  mean_c,
            })

        frontiers.sort(key=lambda f: f["size"], reverse=True)
        return frontiers

    def _publish_frontiers(self):
        if not self._origin_set:
            return
        frontiers = self._find_frontiers()
        msg       = String()
        msg.data  = json.dumps({
            "n_frontiers": len(frontiers),
            "frontiers":   frontiers[:10],
        })
        self._pub_frontiers.publish(msg)
        if frontiers:
            best = frontiers[0]
            self.get_logger().info(
                f"[Frontier] {len(frontiers)} frontier | "
                f"best=({best['x']:.1f},{best['y']:.1f}) "
                f"size={best['size']}",
                throttle_duration_sec=3.0,
            )

    # ── publish grid ──────────────────────────────────────────────────────

    def _publish_grid(self):
        if not self._origin_set:
            return
        binary   = (self._grid_prob >= self._occ).astype(np.int8)
        msg      = String()
        msg.data = json.dumps({
            "origin_x":  round(self._ox, 4),
            "origin_y":  round(self._oy, 4),
            "drone_x":   round(self._drone_x,   3),
            "drone_y":   round(self._drone_y,   3),
            "drone_z":   round(self._drone_z,   3),
            "drone_yaw": round(self._drone_yaw, 4),
            "rows":      self._rows,
            "cols":      self._cols,
            "cell_size": self._cell,
            "n":         max(self._rows, self._cols),
            "grid":      binary.flatten().tolist(),
        })
        self._pub_grid.publish(msg)

    # ── visualisasi ───────────────────────────────────────────────────────

    def _publish_visual(self):
        """
        Layer visualisasi:
          Hitam      = unknown (belum pernah dipindai)
          Abu gelap  = known free
          Putih      = occupied obstacle
          Hijau muda = jejak drone (visited)
          Hijau      = posisi drone sekarang
          Cyan       = frontier cells
          Biru kecil = origin grid (titik referensi)
        """
        if not self._origin_set:
            return

        VIS_W = min(int(self._cols * 4), 600)
        VIS_H = min(int(self._rows * 4), 400)
        sc_c  = VIS_W / self._cols
        sc_r  = VIS_H / self._rows

        canvas = np.zeros((VIS_H, VIS_W, 3), dtype=np.uint8)

        # Known free → abu gelap
        known_free = (
            (self._grid_known == 1)
            & (self._grid_prob < self._occ)
        )
        kf = cv2.resize(
            (known_free * 45).astype(np.uint8),
            (VIS_W, VIS_H), interpolation=cv2.INTER_NEAREST,
        )
        canvas[:, :] = np.stack([kf, kf, kf], axis=-1)

        # Occupied → putih
        occ = cv2.resize(
            (self._grid_prob >= self._occ).astype(np.uint8) * 220,
            (VIS_W, VIS_H), interpolation=cv2.INTER_NEAREST,
        )
        canvas[occ > 0] = [220, 220, 220]

        # Visited → hijau muda
        vis = cv2.resize(
            (self._grid_visited * 60).astype(np.uint8),
            (VIS_W, VIS_H), interpolation=cv2.INTER_NEAREST,
        )
        mask_vis = vis > 0
        canvas[mask_vis, 0] = 0
        canvas[mask_vis, 1] = 80
        canvas[mask_vis, 2] = 0

        # Frontiers → cyan
        frontiers = self._find_frontiers()
        for fr in frontiers[:8]:
            fc  = int(fr["col"] * sc_c)
            frr = int(fr["row"] * sc_r)
            if 0 <= fc < VIS_W and 0 <= frr < VIS_H:
                cv2.circle(canvas, (fc, frr), 3, (0, 200, 200), -1)

        # Posisi drone → hijau + heading arrow
        dr, dc = self.world_to_cell(self._drone_x, self._drone_y)
        dpx    = int(dc * sc_c)
        dpy    = int(dr * sc_r)
        if 0 <= dpx < VIS_W and 0 <= dpy < VIS_H:
            cv2.circle(canvas, (dpx, dpy), 6, (0, 255, 0), -1)
            ax = int(dpx + 16 * math.cos(self._drone_yaw))
            ay = int(dpy - 16 * math.sin(self._drone_yaw))
            cv2.arrowedLine(
                canvas, (dpx, dpy), (ax, ay),
                (0, 200, 255), 2
            )

        # Origin grid → tanda silang biru
        # (seharusnya di pojok kiri-tengah gambar)
        origin_col = 0
        origin_row = int(self._rows / 2 * sc_r)
        cv2.drawMarker(
            canvas, (origin_col, origin_row),
            (255, 80, 0), cv2.MARKER_CROSS, 10, 1
        )

        # Header info
        cv2.putText(
            canvas,
            f"Global map {self._map_w:.0f}x{self._map_h:.0f}m | "
            f"origin=({self._ox:.1f},{self._oy:.1f})",
            (4, 13), cv2.FONT_HERSHEY_SIMPLEX,
            0.36, (180, 180, 180), 1
        )
        cv2.putText(
            canvas,
            f"drone ENU=({self._drone_x:.1f},{self._drone_y:.1f}) | "
            f"frontiers={len(frontiers)}",
            (4, 25), cv2.FONT_HERSHEY_SIMPLEX,
            0.34, (120, 120, 120), 1
        )

        # Legend
        y0 = VIS_H - 4
        items = [
            ((0, 255, 0),    "drone"),
            ((0, 200, 200),  "frontier"),
            ((0, 80, 0),     "visited"),
            ((220,220,220),  "obstacle"),
            ((255, 80, 0),   "origin"),
        ]
        x_leg = 4
        for col_c, label in items:
            cv2.rectangle(
                canvas,
                (x_leg, y0-10), (x_leg+10, y0),
                col_c, -1
            )
            cv2.putText(
                canvas, label,
                (x_leg+13, y0-2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.28, (150,150,150), 1
            )
            x_leg += 13 + len(label)*5 + 8

        out_msg = self._bridge.cv2_to_imgmsg(canvas, encoding="bgr8")
        self._pub_visual.publish(out_msg)


def main(args=None):
    rclpy.init(args=args)
    node = GridMapNode()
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