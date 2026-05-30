#!/usr/bin/env python3
"""
depth_to_pointcloud_node.py

Mengkonversi depth image + camera_info ke PointCloud2 untuk dikonsumsi octomap_server.
Tidak butuh depth_image_proc — konversi dilakukan manual dengan NumPy.

Input:
  /realsense/depth/float32      sensor_msgs/Image      (32FC1, meter)
  /realsense/depth/camera_info  sensor_msgs/CameraInfo

Output:
  /realsense/depth/points       sensor_msgs/PointCloud2
"""

import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField


class DepthToPointcloudNode(Node):

    def __init__(self):
        super().__init__("depth_to_pointcloud_node")

        self.declare_parameter("min_range",   0.15)
        self.declare_parameter("max_range",   4.0)
        self.declare_parameter("skip_pixels", 2)    # downsample: 1 titik per N pixel

        self.min_range  = self.get_parameter("min_range").value
        self.max_range  = self.get_parameter("max_range").value
        self.skip       = max(1, int(self.get_parameter("skip_pixels").value))

        self.bridge    = CvBridge()
        self.cam_info  = None

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.pub_cloud = self.create_publisher(
            PointCloud2, "/realsense/depth/points", sensor_qos
        )

        self.sub_info = self.create_subscription(
            CameraInfo, "/realsense/depth/camera_info", self._on_info, sensor_qos
        )
        self.sub_depth = self.create_subscription(
            Image, "/realsense/depth/float32", self._on_depth, sensor_qos
        )

        self.get_logger().info(
            f"DepthToPointcloudNode aktif | skip={self.skip} | "
            f"range=[{self.min_range}, {self.max_range}]m"
        )

    def _on_info(self, msg: CameraInfo):
        self.cam_info = msg

    def _on_depth(self, msg: Image):
        if self.cam_info is None:
            return

        try:
            depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding="32FC1")
        except Exception as e:
            self.get_logger().warn(f"imgmsg_to_cv2 gagal: {e}", throttle_duration_sec=2.0)
            return

        fx = self.cam_info.k[0]
        fy = self.cam_info.k[4]
        cx = self.cam_info.k[2]
        cy = self.cam_info.k[5]

        h, w = depth.shape
        skip = self.skip

        # Grid indeks pixel dengan downsampling
        v_idx, u_idx = np.mgrid[0:h:skip, 0:w:skip]
        z = depth[v_idx, u_idx]

        # Filter: range valid dan finite
        valid = (z >= self.min_range) & (z <= self.max_range) & np.isfinite(z)

        z_v = z[valid].astype(np.float32)
        u_v = u_idx[valid].astype(np.float32)
        v_v = v_idx[valid].astype(np.float32)

        # Back-project ke koordinat 3D kamera (kamera optical: z=forward, x=right, y=down)
        x = (u_v - cx) / fx * z_v
        y = (v_v - cy) / fy * z_v

        points = np.column_stack([x, y, z_v]).astype(np.float32)

        self.pub_cloud.publish(self._to_pointcloud2(points, msg.header))

    @staticmethod
    def _to_pointcloud2(points: np.ndarray, header) -> PointCloud2:
        msg = PointCloud2()
        msg.header     = header
        msg.height     = 1
        msg.width      = len(points)
        msg.is_dense   = False
        msg.is_bigendian = False
        msg.fields = [
            PointField(name="x", offset=0,  datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4,  datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8,  datatype=PointField.FLOAT32, count=1),
        ]
        msg.point_step = 12
        msg.row_step   = 12 * len(points)
        msg.data       = points.tobytes()
        return msg


def main(args=None):
    rclpy.init(args=args)
    node = DepthToPointcloudNode()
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
