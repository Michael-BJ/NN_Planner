#!/usr/bin/env python3
"""
octomap_node.py
===============
Membangun 3D voxel map dari depth camera RealSense / Gazebo dan pose drone PX4,
lalu mempublikasikannya untuk divisualisasikan di RViz2 saat navigasi.

Pipeline:
  1. Terima depth image (32FC1, meter) dari /realsense/depth/float32
  2. Terima camera intrinsics dari /realsense/depth/camera_info
  3. Terima drone pose ENU dari /px4/sensors (JSON)
  4. Proyeksikan tiap pixel depth ke titik 3D di frame map
  5. Masukkan titik-titik ke sparse voxel grid (log-odds updates)
  6. Publikasikan visualisasi ke RViz2

Topics:
  Sub:  /realsense/depth/float32       sensor_msgs/Image (32FC1, meter)
        /realsense/depth/camera_info   sensor_msgs/CameraInfo
        /px4/sensors                   std_msgs/String (JSON)
  Pub:  /octomap/occupied_cells        visualization_msgs/MarkerArray  (voxel 3D)
        /octomap/projected_map         nav_msgs/OccupancyGrid          (proyeksi 2D)
        /octomap/points                sensor_msgs/PointCloud2         (scan frame ini)
  TF:   map → base_link               (dari drone pose, update tiap frame)
        base_link → camera_depth_frame (static, kamera di hidung drone)

JSON format /px4/sensors yang dipakai:
  {
    "local_x": float,   # ENU East  (m)
    "local_y": float,   # ENU North (m)
    "local_z": float,   # ENU Up    (m)
    "yaw":     float,   # radian, CCW dari East
    "imu": {"roll_deg": float, "pitch_deg": float}  # opsional
  }
"""

import json
import math
from typing import Dict, Tuple

import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Point, TransformStamped
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy,
)
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from std_msgs.msg import ColorRGBA, String
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

# ─── QoS ────────────────────────────────────────────────────────────────────
_SENSOR_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
    durability=DurabilityPolicy.VOLATILE,
)
_RELIABLE_QOS = QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE,
    history=HistoryPolicy.KEEP_LAST,
    depth=5,
)

# ─── Rotasi kamera → body ────────────────────────────────────────────────────
# Kamera menghadap ke depan (optical frame: z=forward, x=right, y=down)
# Body ENU: x=forward, y=left, z=up
# Mapping: body_x = cam_z, body_y = -cam_x, body_z = -cam_y
_R_BODY_FROM_CAM = np.array([
    [0.0,  0.0,  1.0],   # body_x = cam_z
    [-1.0, 0.0,  0.0],   # body_y = -cam_x
    [0.0, -1.0,  0.0],   # body_z = -cam_y
], dtype=np.float64)

# Quaternion untuk static TF base_link → camera_depth_frame
# Inverse dari R_BODY_FROM_CAM, yaitu R_CAM_FROM_BODY
# RPY = (-90°, 0°, -90°) → quaternion (w=0.5, x=-0.5, y=-0.5, z=0.5)
_CAM_TF_Q = {"w": 0.5, "x": -0.5, "y": -0.5, "z": 0.5}


def _rpy_to_rot_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Matriks rotasi Rz(yaw)·Ry(pitch)·Rx(roll) untuk frame ENU."""
    cy, sy = math.cos(yaw),   math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll),  math.sin(roll)
    return np.array([
        [cy*cp,  cy*sp*sr - sy*cr,  cy*sp*cr + sy*sr],
        [sy*cp,  sy*sp*sr + cy*cr,  sy*sp*cr - cy*sr],
        [-sp,    cp*sr,              cp*cr           ],
    ], dtype=np.float64)


def _rpy_to_quat(roll: float, pitch: float, yaw: float) -> dict:
    cy, sy = math.cos(yaw/2),   math.sin(yaw/2)
    cp, sp = math.cos(pitch/2), math.sin(pitch/2)
    cr, sr = math.cos(roll/2),  math.sin(roll/2)
    return {
        "w": cr*cp*cy + sr*sp*sy,
        "x": sr*cp*cy - cr*sp*sy,
        "y": cr*sp*cy + sr*cp*sy,
        "z": cr*cp*sy - sr*sp*cy,
    }


# ─── Sparse Voxel Grid ───────────────────────────────────────────────────────
class _VoxelGrid:
    """Log-odds voxel grid menggunakan Python dict sebagai sparse container."""

    _HIT   =  0.85
    _MISS  = -0.40
    _CLAMP = (-2.0, 3.5)
    _THRESH = 0.50   # log-odds > 0.5 → occupied

    def __init__(self, resolution: float):
        self.res = resolution
        self._data: Dict[Tuple[int, int, int], float] = {}

    def _key(self, x: float, y: float, z: float) -> Tuple[int, int, int]:
        r = self.res
        return (int(math.floor(x / r)),
                int(math.floor(y / r)),
                int(math.floor(z / r)))

    def insert_bulk(self, pts: np.ndarray) -> None:
        """pts: float64 Nx3 array (x, y, z) dalam frame map."""
        keys = np.floor(pts / self.res).astype(np.int32)
        lo_min, lo_max = self._CLAMP
        get = self._data.get
        hit = self._HIT
        for k in keys:
            t = (int(k[0]), int(k[1]), int(k[2]))
            v = get(t, 0.0) + hit
            self._data[t] = v if v < lo_max else lo_max

    def get_occupied_centers(self) -> np.ndarray:
        """Kembalikan pusat voxel occupied (Nx3)."""
        thresh = self._THRESH
        half   = self.res * 0.5
        res    = self.res
        result = []
        for (ix, iy, iz), v in self._data.items():
            if v > thresh:
                result.append((ix*res + half, iy*res + half, iz*res + half))
        return np.array(result, dtype=np.float32) if result else np.empty((0, 3), np.float32)

    def size(self) -> int:
        return len(self._data)

    def trim_to(self, max_n: int) -> None:
        if len(self._data) <= max_n:
            return
        # Buang voxel dengan log-odds terendah (paling tidak yakin)
        items = sorted(self._data.items(), key=lambda kv: kv[1])
        keep  = dict(items[len(items) - max_n:])
        self._data = keep


# ─── Node Utama ──────────────────────────────────────────────────────────────
class OctoMapNode(Node):

    def __init__(self):
        super().__init__("octomap_node")

        # ── Parameter ───────────────────────────────────────────────────────
        self.declare_parameter("voxel_size",     0.20)  # meter
        self.declare_parameter("d_min",          0.30)  # jarak minimum depth
        self.declare_parameter("d_max",          4.00)  # jarak maksimum depth
        self.declare_parameter("depth_step",        4)  # stride pixel (1=full, 4=tiap 4px)
        self.declare_parameter("z_min",         -0.50)  # batas bawah ketinggian map
        self.declare_parameter("z_max",          4.00)  # batas atas ketinggian map
        self.declare_parameter("max_voxels",   200_000) # trim jika melebihi
        self.declare_parameter("pub_rate_hz",    2.00)  # rate publikasi marker
        self.declare_parameter("cam_x_offset",   0.10)  # offset kamera dari center drone (m)
        self.declare_parameter("cam_z_offset",   0.02)

        self.voxel_size = self.get_parameter("voxel_size").value
        self.d_min      = self.get_parameter("d_min").value
        self.d_max      = self.get_parameter("d_max").value
        self.step       = self.get_parameter("depth_step").value
        self.z_min      = self.get_parameter("z_min").value
        self.z_max      = self.get_parameter("z_max").value
        self.max_voxels = self.get_parameter("max_voxels").value
        pub_rate        = self.get_parameter("pub_rate_hz").value
        self.cam_x_off  = self.get_parameter("cam_x_offset").value
        self.cam_z_off  = self.get_parameter("cam_z_offset").value

        # ── State ────────────────────────────────────────────────────────────
        self.bridge      = CvBridge()
        self.voxels      = _VoxelGrid(self.voxel_size)
        self.cam_info: CameraInfo | None = None

        self.drone_x     = 0.0
        self.drone_y     = 0.0
        self.drone_z     = 0.0
        self.drone_yaw   = 0.0
        self.drone_pitch = 0.0
        self.drone_roll  = 0.0
        self.got_pose    = False

        # ── TF ───────────────────────────────────────────────────────────────
        self.tf_dyn    = TransformBroadcaster(self)
        self.tf_static = StaticTransformBroadcaster(self)
        self._send_static_tf()

        # ── Publishers ───────────────────────────────────────────────────────
        self.pub_markers = self.create_publisher(
            MarkerArray, "/octomap/occupied_cells", 1)
        self.pub_grid = self.create_publisher(
            OccupancyGrid, "/octomap/projected_map", 1)
        self.pub_cloud = self.create_publisher(
            PointCloud2, "/octomap/points", _SENSOR_QOS)

        # ── Subscribers ──────────────────────────────────────────────────────
        self.create_subscription(
            Image,      "/realsense/depth/float32",
            self._on_depth,   _SENSOR_QOS)
        self.create_subscription(
            CameraInfo, "/realsense/depth/camera_info",
            self._on_cam_info, _SENSOR_QOS)
        self.create_subscription(
            String,     "/px4/sensors",
            self._on_sensors, _RELIABLE_QOS)

        # ── Timers ───────────────────────────────────────────────────────────
        self.create_timer(1.0 / pub_rate, self._publish_visualization)
        # Kirim TF secara periodik agar tree tidak expired
        self.create_timer(0.05, self._publish_drone_tf)

        self.get_logger().info(
            f"[octomap] started | voxel={self.voxel_size}m "
            f"d=[{self.d_min},{self.d_max}]m step={self.step}")

    # ── Static TF: base_link → camera_depth_frame ───────────────────────────
    def _send_static_tf(self):
        t = TransformStamped()
        t.header.stamp    = self.get_clock().now().to_msg()
        t.header.frame_id = "base_link"
        t.child_frame_id  = "camera_depth_frame"
        t.transform.translation.x = self.cam_x_off
        t.transform.translation.y = 0.0
        t.transform.translation.z = self.cam_z_off
        q = _CAM_TF_Q
        t.transform.rotation.w = q["w"]
        t.transform.rotation.x = q["x"]
        t.transform.rotation.y = q["y"]
        t.transform.rotation.z = q["z"]
        self.tf_static.sendTransform(t)

    # ── Dynamic TF: map → base_link ─────────────────────────────────────────
    def _publish_drone_tf(self):
        t = TransformStamped()
        t.header.stamp    = self.get_clock().now().to_msg()
        t.header.frame_id = "map"
        t.child_frame_id  = "base_link"
        t.transform.translation.x = self.drone_x
        t.transform.translation.y = self.drone_y
        t.transform.translation.z = self.drone_z
        q = _rpy_to_quat(self.drone_roll, self.drone_pitch, self.drone_yaw)
        t.transform.rotation.w = q["w"]
        t.transform.rotation.x = q["x"]
        t.transform.rotation.y = q["y"]
        t.transform.rotation.z = q["z"]
        self.tf_dyn.sendTransform(t)

    # ── Callback: sensor pose ────────────────────────────────────────────────
    def _on_sensors(self, msg: String):
        try:
            d = json.loads(msg.data)
            self.drone_x   = float(d.get("local_x", self.drone_x))
            self.drone_y   = float(d.get("local_y", self.drone_y))
            self.drone_z   = float(d.get("local_z", self.drone_z))
            self.drone_yaw = float(d.get("yaw",     self.drone_yaw))
            imu = d.get("imu", {})
            self.drone_roll  = math.radians(float(imu.get("roll_deg",  0.0)))
            self.drone_pitch = math.radians(float(imu.get("pitch_deg", 0.0)))
            self.got_pose = True
        except Exception as e:
            self.get_logger().warn(f"[octomap] sensor parse error: {e}",
                                   throttle_duration_sec=5.0)

    # ── Callback: camera info ────────────────────────────────────────────────
    def _on_cam_info(self, msg: CameraInfo):
        self.cam_info = msg

    # ── Callback: depth image ────────────────────────────────────────────────
    def _on_depth(self, msg: Image):
        if not self.got_pose or self.cam_info is None:
            return

        try:
            depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding="32FC1")
        except Exception as e:
            self.get_logger().warn(f"[octomap] depth conv: {e}",
                                   throttle_duration_sec=5.0)
            return

        H, W = depth.shape
        fx = self.cam_info.k[0]
        fy = self.cam_info.k[4]
        cx = self.cam_info.k[2]
        cy_c = self.cam_info.k[5]

        # Subsampling grid pixel
        s = self.step
        u_arr = np.arange(0, W, s, dtype=np.float32)
        v_arr = np.arange(0, H, s, dtype=np.float32)
        uu, vv = np.meshgrid(u_arr, v_arr)
        uu = uu.ravel()
        vv = vv.ravel()
        zz = depth[vv.astype(np.int32), uu.astype(np.int32)].astype(np.float64)

        mask = np.isfinite(zz) & (zz >= self.d_min) & (zz <= self.d_max)
        uu, vv, zz = uu[mask], vv[mask], zz[mask]
        if len(zz) == 0:
            return

        # Proyeksi ke camera optical frame (z=forward, x=right, y=down)
        cam_x = (uu - cx) * zz / fx
        cam_y = (vv - cy_c) * zz / fy
        cam_z = zz
        p_cam = np.stack([cam_x, cam_y, cam_z], axis=1)  # Nx3

        # Camera frame → body frame menggunakan R_BODY_FROM_CAM
        # Tambahkan offset posisi kamera di body frame
        p_body = p_cam @ _R_BODY_FROM_CAM.T
        p_body[:, 0] += self.cam_x_off
        p_body[:, 2] += self.cam_z_off

        # Body frame → map frame menggunakan rotasi drone penuh
        R_map = _rpy_to_rot_matrix(
            self.drone_roll, self.drone_pitch, self.drone_yaw)
        drone_pos = np.array([self.drone_x, self.drone_y, self.drone_z])
        p_map = p_body @ R_map.T + drone_pos

        # Filter berdasarkan ketinggian (z)
        h_mask = (p_map[:, 2] >= self.z_min) & (p_map[:, 2] <= self.z_max)
        p_map = p_map[h_mask]
        if len(p_map) == 0:
            return

        # Masukkan ke voxel grid
        self.voxels.insert_bulk(p_map.astype(np.float64))

        # Publikasikan point cloud frame ini (raw, sebelum voxelisasi)
        self._pub_pointcloud(p_map.astype(np.float32), msg.header.stamp)

        # Trim voxel grid jika terlalu besar
        if self.voxels.size() > self.max_voxels:
            self.voxels.trim_to(self.max_voxels)

    # ── Publikasi PointCloud2 frame ini ─────────────────────────────────────
    def _pub_pointcloud(self, pts: np.ndarray, stamp):
        if len(pts) == 0:
            return
        msg = PointCloud2()
        msg.header.stamp    = stamp
        msg.header.frame_id = "map"
        msg.height = 1
        msg.width  = len(pts)
        msg.fields = [
            PointField(name="x", offset=0,  datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4,  datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8,  datatype=PointField.FLOAT32, count=1),
        ]
        msg.is_bigendian = False
        msg.point_step   = 12
        msg.row_step     = msg.point_step * msg.width
        msg.is_dense     = True
        msg.data         = pts.tobytes()
        self.pub_cloud.publish(msg)

    # ── Publikasi Visualisasi (MarkerArray + OccupancyGrid) ─────────────────
    def _publish_visualization(self):
        occupied = self.voxels.get_occupied_centers()
        if len(occupied) == 0:
            return

        now = self.get_clock().now().to_msg()
        vs  = self.voxel_size

        # ─ MarkerArray: DELETEALL + CUBE_LIST ──────────────────────────────
        clear = Marker()
        clear.header.frame_id = "map"
        clear.header.stamp    = now
        clear.ns     = "octomap_voxels"
        clear.id     = 0
        clear.action = Marker.DELETEALL

        cubes = Marker()
        cubes.header.frame_id = "map"
        cubes.header.stamp    = now
        cubes.ns     = "octomap_voxels"
        cubes.id     = 1
        cubes.type   = Marker.CUBE_LIST
        cubes.action = Marker.ADD
        cubes.scale.x = vs * 0.92
        cubes.scale.y = vs * 0.92
        cubes.scale.z = vs * 0.92
        cubes.pose.orientation.w = 1.0

        z_vals  = occupied[:, 2]
        z_lo    = float(z_vals.min())
        z_range = max(float(z_vals.max()) - z_lo, 1e-3)

        # Batasi jumlah marker agar tidak lag RViz
        max_markers = 80_000
        if len(occupied) > max_markers:
            idx = np.random.choice(len(occupied), max_markers, replace=False)
            occupied = occupied[idx]
            z_vals   = occupied[:, 2]

        for (ox, oy, oz) in occupied:
            pt = Point()
            pt.x, pt.y, pt.z = float(ox), float(oy), float(oz)
            cubes.points.append(pt)

            # Warna berdasarkan ketinggian: biru(rendah) → hijau → merah(tinggi)
            t = (float(oz) - z_lo) / z_range
            c = ColorRGBA()
            c.a = 0.85
            if t < 0.5:
                c.r = 0.0
                c.g = t * 2.0
                c.b = 1.0 - t * 2.0
            else:
                c.r = (t - 0.5) * 2.0
                c.g = 1.0 - (t - 0.5) * 2.0
                c.b = 0.0
            cubes.colors.append(c)

        ma = MarkerArray()
        ma.markers = [clear, cubes]
        self.pub_markers.publish(ma)

        # ─ OccupancyGrid: proyeksi 2D (semua occupied cell di-project ke XY) ─
        self._publish_occ_grid(occupied, now)

        self.get_logger().info(
            f"[octomap] voxels={self.voxels.size()} "
            f"markers={len(cubes.points)}",
            throttle_duration_sec=10.0)

    def _publish_occ_grid(self, occupied: np.ndarray, stamp):
        if len(occupied) == 0:
            return
        res    = self.voxel_size
        margin = 5.0

        x_min = float(occupied[:, 0].min()) - margin
        y_min = float(occupied[:, 1].min()) - margin
        x_max = float(occupied[:, 0].max()) + margin
        y_max = float(occupied[:, 1].max()) + margin

        cols = max(1, int(math.ceil((x_max - x_min) / res)))
        rows = max(1, int(math.ceil((y_max - y_min) / res)))
        if cols * rows > 2_000_000:
            return

        grid_arr = np.zeros((rows, cols), dtype=np.int8)
        c_idx = np.clip(
            ((occupied[:, 0] - x_min) / res).astype(int), 0, cols - 1)
        r_idx = np.clip(
            ((occupied[:, 1] - y_min) / res).astype(int), 0, rows - 1)
        grid_arr[r_idx, c_idx] = 100

        og = OccupancyGrid()
        og.header.stamp    = stamp
        og.header.frame_id = "map"
        og.info.resolution = res
        og.info.width      = cols
        og.info.height     = rows
        og.info.origin.position.x = x_min
        og.info.origin.position.y = y_min
        og.info.origin.position.z = 0.0
        og.info.origin.orientation.w = 1.0
        og.data = grid_arr.flatten().tolist()
        self.pub_grid.publish(og)


def main(args=None):
    rclpy.init(args=args)
    node = OctoMapNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
