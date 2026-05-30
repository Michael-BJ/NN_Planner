#!/usr/bin/env python3
"""
dstar_planner_node.py  (v5 — dynamic origin + goal validation)
==============================================================
Perubahan dari v4:
  - Validasi bahwa goal berada dalam batas grid sebelum plan
  - Log warning jika goal berada di luar grid
  - Sinkron dengan origin dinamis dari grid_map_node v5
  - Tambah debug info: koordinat goal dalam cell vs world

Topics:
  Sub : /grid_map              (std_msgs/String JSON)
        /grid_map/frontiers    (std_msgs/String JSON)
        /px4/sensors           (std_msgs/String JSON)
        /dstar/replan_trigger  (std_msgs/String JSON)
  Pub : /dstar/waypoints       (std_msgs/String JSON)
        /dstar/path_image      (sensor_msgs/Image BGR)
"""

import heapq
import json
import math

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String


# ═══════════════════════════════════════════════════════════════════════════
# D* Lite core
# ═══════════════════════════════════════════════════════════════════════════

class DStarLite:

    INF = float("inf")

    def __init__(self, rows: int, cols: int, cell_size: float):
        self.rows      = rows
        self.cols      = cols
        self.cell_size = cell_size

        self.g:   dict = {}
        self.rhs: dict = {}

        self._grid:    np.ndarray = np.zeros((rows, cols), dtype=np.int8)
        self._start:   tuple      = (rows // 2, 0)
        self._goal:    tuple      = (rows // 2, cols - 1)
        self._km:      float      = 0.0
        self._open:    list       = []
        self._in_open: set        = set()

    def _g(self, s):   return self.g.get(s,   self.INF)
    def _rhs(self, s): return self.rhs.get(s, self.INF)

    def _h(self, s) -> float:
        return math.hypot(
            s[0] - self._start[0],
            s[1] - self._start[1],
        )

    def _key(self, s):
        g_rhs = min(self._g(s), self._rhs(s))
        return (g_rhs + self._h(s) + self._km, g_rhs)

    def _neighbors(self, s):
        r, c = s
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.rows and 0 <= nc < self.cols:
                    yield (nr, nc), math.hypot(dr, dc)

    def _cost(self, _s, s2) -> float:
        if self._grid[s2[0], s2[1]] == 1:
            return self.INF
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nr, nc = s2[0] + dr, s2[1] + dc
                if 0 <= nr < self.rows and 0 <= nc < self.cols:
                    if self._grid[nr, nc] == 1:
                        return 3.0
        return math.hypot(s2[0] - _s[0], s2[1] - _s[1])

    def _update_vertex(self, s):
        if s != self._goal:
            best = self.INF
            for nb, _ in self._neighbors(s):
                v = self._cost(s, nb) + self._g(nb)
                if v < best:
                    best = v
            self.rhs[s] = best
        self._in_open.discard(s)
        if self._g(s) != self._rhs(s):
            heapq.heappush(self._open, (self._key(s), s))
            self._in_open.add(s)

    def initialize(self, start, goal, grid):
        self._start    = start
        self._goal     = goal
        self._grid     = grid.copy()
        self._km       = 0.0
        self.g         = {}
        self.rhs       = {}
        self._open     = []
        self._in_open  = set()
        self.rhs[goal] = 0.0
        heapq.heappush(self._open, (self._key(goal), goal))
        self._in_open.add(goal)

    def compute_shortest_path(self, max_iter: int = 10000):
        itr = 0
        while self._open and itr < max_iter:
            itr += 1
            k_old, s = heapq.heappop(self._open)
            self._in_open.discard(s)
            k_new = self._key(s)
            if k_old < k_new:
                heapq.heappush(self._open, (k_new, s))
                self._in_open.add(s)
                continue
            if self._g(s) > self._rhs(s):
                self.g[s] = self._rhs(s)
                for nb, _ in self._neighbors(s):
                    self._update_vertex(nb)
            else:
                self.g[s] = self.INF
                self._update_vertex(s)
                for nb, _ in self._neighbors(s):
                    self._update_vertex(nb)
            if s == self._start:
                break

    def update_cells(self, changed, new_grid):
        self._grid = new_grid.copy()
        for cell in changed:
            self._update_vertex(cell)
            for nb, _ in self._neighbors(cell):
                self._update_vertex(nb)

    def extract_path(self):
        path = [self._start]
        s    = self._start
        seen = {s}
        for _ in range(self.rows * self.cols):
            if s == self._goal:
                break
            best_nb   = None
            best_cost = self.INF
            for nb, _ in self._neighbors(s):
                if nb in seen:
                    continue
                c = self._cost(s, nb) + self._g(nb)
                if c < best_cost:
                    best_cost = c
                    best_nb   = nb
            if best_nb is None or best_cost >= self.INF:
                return []
            s = best_nb
            seen.add(s)
            path.append(s)
        return path if path and path[-1] == self._goal else []

    def world_to_cell(self, x, y, ox, oy):
        col = int((x - ox) / self.cell_size)
        row = int((y - oy) / self.cell_size)
        row = max(0, min(self.rows - 1, row))
        col = max(0, min(self.cols - 1, col))
        return row, col

    def cell_to_world(self, row, col, ox, oy):
        x = col * self.cell_size + ox + self.cell_size / 2
        y = row * self.cell_size + oy + self.cell_size / 2
        return x, y


# ═══════════════════════════════════════════════════════════════════════════
# ROS2 node
# ═══════════════════════════════════════════════════════════════════════════

class DStarPlannerNode(Node):

    def __init__(self):
        super().__init__("dstar_planner_node")

        self.declare_parameter("goal_x",           20.0)
        self.declare_parameter("goal_y",            0.0)
        self.declare_parameter("target_alt",        2.0)
        self.declare_parameter("waypoint_spacing",  1.0)
        self.declare_parameter("replan_threshold",  3)
        self.declare_parameter("goal_mode",        "fixed")

        self._goal_x    = self.get_parameter("goal_x").value
        self._goal_y    = self.get_parameter("goal_y").value
        self._alt       = self.get_parameter("target_alt").value
        self._wp_space  = self.get_parameter("waypoint_spacing").value
        self._replan_t  = self.get_parameter("replan_threshold").value
        self._goal_mode = self.get_parameter("goal_mode").value

        self._drone_x    = 0.0
        self._drone_y    = 0.0
        self._grid_ox    = None   # None = belum dapat origin dari grid_map
        self._grid_oy    = None
        self._last_grid: np.ndarray | None = None
        self._dstar:     DStarLite | None  = None
        self._init_done  = False
        self._last_goal  = None
        self._frontiers: list = []

        self._bridge = CvBridge()

        self.create_subscription(
            String, "/grid_map",             self._cb_grid,    10
        )
        self.create_subscription(
            String, "/px4/sensors",          self._cb_sensors, 10
        )
        self.create_subscription(
            String, "/dstar/replan_trigger", self._cb_replan_trigger, 10
        )
        self.create_subscription(
            String, "/grid_map/frontiers",   self._cb_frontiers, 10
        )

        self._pub_wp  = self.create_publisher(
            String, "/dstar/waypoints",   10
        )
        self._pub_vis = self.create_publisher(
            Image,  "/dstar/path_image",  10
        )

        self.get_logger().info(
            f"DStarPlannerNode v5 | mode={self._goal_mode} | "
            f"goal=({self._goal_x},{self._goal_y}) | "
            f"menunggu /grid_map dengan origin..."
        )

    # ── callbacks ─────────────────────────────────────────────────────────

    def _cb_sensors(self, msg: String):
        try:
            d = json.loads(msg.data)
            self._drone_x = d.get("local_x", self._drone_x)
            self._drone_y = d.get("local_y", self._drone_y)
        except Exception:
            pass

    def _cb_frontiers(self, msg: String):
        try:
            d = json.loads(msg.data)
            self._frontiers = d.get("frontiers", [])
        except Exception:
            pass

    def _get_current_goal(self):
        if self._goal_mode == "frontier" and self._frontiers:
            best = self._frontiers[0]
            return best["x"], best["y"]
        return self._goal_x, self._goal_y

    def _goal_in_grid(self, gx, gy, ox, oy,
                      rows, cols, cell) -> bool:
        """Cek apakah goal masuk dalam batas grid."""
        col = (gx - ox) / cell
        row = (gy - oy) / cell
        return (0 <= col < cols) and (0 <= row < rows)

    def _cb_grid(self, msg: String):
        try:
            data = json.loads(msg.data)
        except Exception:
            return

        # Ambil origin dari grid_map (sudah dinamis dari v5)
        ox   = data.get("origin_x", 0.0)
        oy   = data.get("origin_y", 0.0)
        rows = data.get("rows", data.get("n", 60))
        cols = data.get("cols", data.get("n", 60))
        cell = data["cell_size"]

        # Simpan origin untuk dipakai replan trigger
        self._grid_ox = ox
        self._grid_oy = oy

        grid_flat = np.array(
            data["grid"], dtype=np.int8
        ).reshape(rows, cols)

        # Init atau reinit jika dimensi berubah
        if (self._dstar is None
                or self._dstar.rows != rows
                or self._dstar.cols != cols):
            self._dstar     = DStarLite(rows, cols, cell)
            self._init_done = False
            self.get_logger().info(
                f"[D* v5] Init grid {rows}x{cols} | "
                f"origin=({ox:.2f},{oy:.2f}) | "
                f"coverage: x=[{ox:.1f}..{ox+cols*cell:.1f}] "
                f"y=[{oy:.1f}..{oy+rows*cell:.1f}]"
            )

        changed: list = []
        if (self._last_grid is not None
                and self._last_grid.shape == grid_flat.shape):
            diff    = self._last_grid != grid_flat
            changed = list(zip(*np.where(diff)))
        self._last_grid = grid_flat.copy()

        gx, gy = self._get_current_goal()

        # Validasi goal dalam grid — log warning jika di luar
        if not self._goal_in_grid(gx, gy, ox, oy, rows, cols, cell):
            self.get_logger().warn(
                f"[D* v5] Goal ({gx:.1f},{gy:.1f}) di LUAR grid! "
                f"Grid coverage: x=[{ox:.1f}..{ox+cols*cell:.1f}] "
                f"y=[{oy:.1f}..{oy+rows*cell:.1f}] | "
                f"Kurangi goal_x atau perbesar map_width.",
                throttle_duration_sec=3.0,
            )

        start_cell = self._dstar.world_to_cell(
            self._drone_x, self._drone_y, ox, oy
        )
        goal_cell  = self._dstar.world_to_cell(gx, gy, ox, oy)

        goal_changed = self._last_goal != (gx, gy)
        if goal_changed:
            self._last_goal  = (gx, gy)
            self._init_done  = False
            self.get_logger().info(
                f"[D* v5] Goal baru → ({gx:.1f},{gy:.1f}) "
                f"= cell {goal_cell}"
            )

        if not self._init_done:
            self._dstar.initialize(start_cell, goal_cell, grid_flat)
            self._dstar.compute_shortest_path()
            self._init_done = True
            self.get_logger().info(
                f"[D* v5] Path computed | "
                f"start={start_cell} goal={goal_cell} | "
                f"start_world=({self._drone_x:.1f},{self._drone_y:.1f}) "
                f"goal_world=({gx:.1f},{gy:.1f})"
            )
        elif len(changed) >= self._replan_t:
            self._dstar._start = start_cell
            self._dstar.update_cells(changed, grid_flat)
            self._dstar.compute_shortest_path()
            self.get_logger().info(
                f"[D* v5] Replan grid | {len(changed)} sel berubah",
                throttle_duration_sec=1.0,
            )
        else:
            old = self._dstar._start
            if old != start_cell:
                self._dstar._km   += self._dstar._h(old)
                self._dstar._start = start_cell

        self._extract_and_publish(
            ox, oy, grid_flat, start_cell, goal_cell, gx, gy
        )

    def _cb_replan_trigger(self, msg: String):
        if not self._init_done or self._dstar is None:
            return
        if self._last_grid is None:
            return
        if self._grid_ox is None:
            return
        try:
            d       = json.loads(msg.data)
            drone_x = d.get("drone_x", self._drone_x)
            drone_y = d.get("drone_y", self._drone_y)
            reason  = d.get("reason",  "vfh_avoid")
        except Exception:
            return

        ox = self._grid_ox
        oy = self._grid_oy

        old_start = self._dstar._start
        new_start = self._dstar.world_to_cell(drone_x, drone_y, ox, oy)

        self._dstar._km   += self._dstar._h(old_start)
        self._dstar._start = new_start
        self._dstar._update_vertex(new_start)
        for nb, _ in self._dstar._neighbors(new_start):
            self._dstar._update_vertex(nb)
        self._dstar.compute_shortest_path()

        self.get_logger().info(
            f"[D* v5] Replan trigger | reason={reason} | "
            f"pos=({drone_x:.2f},{drone_y:.2f})"
        )

        gx, gy    = self._get_current_goal()
        goal_cell = self._dstar.world_to_cell(gx, gy, ox, oy)
        self._extract_and_publish(
            ox, oy, self._last_grid,
            new_start, goal_cell, gx, gy
        )

    # ── extract dan publish ───────────────────────────────────────────────

    def _extract_and_publish(self, ox, oy, grid,
                             start_cell, goal_cell,
                             gx, gy):
        path_cells = self._dstar.extract_path()

        if not path_cells:
            self.get_logger().warn(
                f"[D* v5] Path tidak ditemukan! "
                f"start={start_cell} goal={goal_cell} "
                f"goal_world=({gx:.1f},{gy:.1f})",
                throttle_duration_sec=2.0,
            )
            self._pub_wp.publish(String(data=json.dumps({
                "origin_x":    ox,
                "origin_y":    oy,
                "n_waypoints": 0,
                "waypoints":   [],
                "goal_mode":   self._goal_mode,
            })))
            return

        waypoints = self._path_to_waypoints(path_cells, ox, oy)
        self._publish_waypoints(waypoints, ox, oy)
        self._publish_visual(
            grid, path_cells, start_cell, goal_cell
        )

        self.get_logger().info(
            f"[D* v5] Path OK | {len(path_cells)} cells | "
            f"{len(waypoints)} waypoints | "
            f"goal_world=({gx:.1f},{gy:.1f})",
            throttle_duration_sec=2.0,
        )

    def _path_to_waypoints(self, path_cells, ox, oy):
        wps     = []
        accum   = 0.0
        prev_xy = None

        for r, c in path_cells:
            x, y = self._dstar.cell_to_world(r, c, ox, oy)
            if prev_xy is None:
                wps.append({
                    "x": round(x, 3),
                    "y": round(y, 3),
                    "z": self._alt,
                })
                prev_xy = (x, y)
                continue
            dist = math.hypot(x - prev_xy[0], y - prev_xy[1])
            accum += dist
            if accum >= self._wp_space:
                wps.append({
                    "x": round(x, 3),
                    "y": round(y, 3),
                    "z": self._alt,
                })
                prev_xy = (x, y)
                accum   = 0.0

        if path_cells:
            r, c   = path_cells[-1]
            gx, gy = self._dstar.cell_to_world(r, c, ox, oy)
            if (not wps
                    or abs(wps[-1]["x"] - gx) > 0.05
                    or abs(wps[-1]["y"] - gy) > 0.05):
                wps.append({
                    "x": round(gx, 3),
                    "y": round(gy, 3),
                    "z": self._alt,
                })
        return wps

    def _publish_waypoints(self, wps, ox, oy):
        msg      = String()
        msg.data = json.dumps({
            "origin_x":    round(ox, 3),
            "origin_y":    round(oy, 3),
            "n_waypoints": len(wps),
            "waypoints":   wps,
            "goal_mode":   self._goal_mode,
        })
        self._pub_wp.publish(msg)

    def _publish_visual(self, grid, path_cells,
                        start, goal):
        rows, cols = grid.shape
        VIS_W = min(cols * 4, 600)
        VIS_H = min(rows * 4, 400)
        sc_c  = VIS_W / cols
        sc_r  = VIS_H / rows

        canvas = np.zeros((VIS_H, VIS_W, 3), dtype=np.uint8)

        # Obstacle → putih-biru
        occ = cv2.resize(
            (grid * 180).astype(np.uint8),
            (VIS_W, VIS_H), interpolation=cv2.INTER_NEAREST,
        )
        canvas[:, :, 0] = occ

        # Path → cyan-kuning
        for r, c in path_cells:
            pr = int(r * sc_r); pc = int(c * sc_c)
            if 0 <= pr < VIS_H and 0 <= pc < VIS_W:
                canvas[pr, pc] = (0, 200, 180)

        # Start → hijau
        sr = int(start[0] * sc_r); sc_ = int(start[1] * sc_c)
        cv2.circle(canvas, (sc_, sr), 5, (0, 255, 0), -1)

        # Goal → merah
        gr = int(goal[0] * sc_r); gc = int(goal[1] * sc_c)
        cv2.circle(canvas, (gc, gr), 5, (0, 0, 255), -1)

        ox_str = f"{self._grid_ox:.1f}" if self._grid_ox else "?"
        oy_str = f"{self._grid_oy:.1f}" if self._grid_oy else "?"

        cv2.putText(
            canvas,
            f"D* v5 | mode={self._goal_mode} | "
            f"path={len(path_cells)} cells | "
            f"origin=({ox_str},{oy_str})",
            (4, 13), cv2.FONT_HERSHEY_SIMPLEX,
            0.36, (80, 220, 120), 1
        )
        cv2.putText(
            canvas,
            f"drone=({self._drone_x:.1f},{self._drone_y:.1f}) | "
            f"goal=({self._goal_x:.1f},{self._goal_y:.1f})",
            (4, 25), cv2.FONT_HERSHEY_SIMPLEX,
            0.34, (120, 120, 120), 1
        )

        out_msg = self._bridge.cv2_to_imgmsg(canvas, encoding="bgr8")
        self._pub_vis.publish(out_msg)


def main(args=None):
    rclpy.init(args=args)
    node = DStarPlannerNode()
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