import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import requests
import rclpy
import torch
import trimesh
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FOUNDATIONPOSE_ROOT = PROJECT_ROOT / "FoundationPose"
if str(FOUNDATIONPOSE_ROOT) not in sys.path:
    sys.path.insert(0, str(FOUNDATIONPOSE_ROOT))

from estimater import (  # noqa: E402
    FoundationPose,
    PoseRefinePredictor,
    ScorePredictor,
    draw_posed_3d_box,
    draw_xyz_axis,
    dr,
    trimesh_add_pure_colored_texture,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="RealSense ROS2 + Qwen bbox + SAM2 mask + FoundationPose realtime tracking"
    )
    parser.add_argument("--mesh_path", required=True, help="目标物体 mesh 路径，支持 obj/stl/ply。")
    parser.add_argument("--object_name", required=True, help="传给 Qwen 的目标物体中文描述。")
    parser.add_argument("--qwen_url", default="http://127.0.0.1:9003/qwen2_vl")
    parser.add_argument("--sam2_url", default="http://127.0.0.1:9002/sam2")
    parser.add_argument("--color_topic", default="/camera/camera/color/image_raw")
    parser.add_argument("--depth_topic", default="/camera/camera/aligned_depth_to_color/image_raw")
    parser.add_argument("--camera_info_topic", default="/camera/camera/color/camera_info")
    parser.add_argument("--pose_topic", default="/foundationpose/object_pose")
    parser.add_argument("--frame_id", default="camera_color_optical_frame")
    parser.add_argument("--tmp_dir", default="/tmp/foundationpose_qwen_sam2")
    parser.add_argument("--apply_scale", type=float, default=1.0, help="mesh 缩放系数。米单位 mesh 用 1.0。")
    parser.add_argument("--est_refine_iter", type=int, default=10)
    parser.add_argument("--track_refine_iter", type=int, default=3)
    parser.add_argument("--min_depth", type=float, default=0.05, help="小于该值的深度会置 0，单位米。")
    parser.add_argument("--max_depth", type=float, default=3.0, help="大于该值的深度会置 0，单位米。")
    parser.add_argument("--request_timeout", type=float, default=120.0)
    parser.add_argument("--retry_init_interval", type=float, default=3.0, help="初始化失败后的重试间隔，单位秒。")
    parser.add_argument("--force_apply_color", action="store_true", help="给无纹理 mesh 强制上色。")
    parser.add_argument("--apply_color", type=json.loads, default="[0, 159, 237]")
    parser.add_argument("--display", action="store_true", default=True, help="显示实时可视化窗口。")
    parser.add_argument("--no_display", action="store_false", dest="display", help="不显示 OpenCV 窗口。")
    parser.add_argument("--save_init_debug", action="store_true", default=True, help="保存第一帧 bbox/mask 调试图。")
    parser.add_argument("--no_save_init_debug", action="store_false", dest="save_init_debug", help="不保存初始化调试图。")
    parser.add_argument("--record_path", default=None, help="保存实时可视化视频的路径，例如 /tmp/foundationpose_demo.mp4。")
    parser.add_argument("--record_fps", type=float, default=30.0, help="保存视频的帧率。")
    return parser.parse_args()


def parse_qwen_bbox(output_text, img_h, img_w):
    if isinstance(output_text, list):
        output_text = output_text[0] if output_text else ""
    text = str(output_text)
    match = re.search(r"\((\d+),\s*(\d+),\s*(\d+),\s*(\d+)\)", text)
    if not match:
        raise ValueError(f"无法从 Qwen 输出中解析 bbox: {text}")

    x1, y1, x2, y2 = [int(v) for v in match.groups()]
    bbox = [
        int(x1 * img_w / 1000),
        int(y1 * img_h / 1000),
        int((x2 - x1) * img_w / 1000),
        int((y2 - y1) * img_h / 1000),
    ]
    bbox[0] = max(0, min(img_w - 1, bbox[0]))
    bbox[1] = max(0, min(img_h - 1, bbox[1]))
    bbox[2] = max(1, min(img_w - bbox[0], bbox[2]))
    bbox[3] = max(1, min(img_h - bbox[1], bbox[3]))
    return bbox


def draw_bbox(image_rgb, bbox_xywh, label):
    vis = cv2.cvtColor(image_rgb.copy(), cv2.COLOR_RGB2BGR)
    x, y, w, h = bbox_xywh
    cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 0, 255), 2)
    cv2.putText(vis, label, (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
    return vis


def mask_to_uint8(mask_path):
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"SAM2 mask 未生成或无法读取: {mask_path}")
    return ((mask > 0).astype(np.uint8) * 255)


def image_msg_to_rgb(msg):
    encoding = msg.encoding.lower()
    channels_by_encoding = {
        "rgb8": 3,
        "bgr8": 3,
        "rgba8": 4,
        "bgra8": 4,
        "mono8": 1,
    }
    if encoding not in channels_by_encoding:
        raise ValueError(f"不支持的 RGB image encoding: {msg.encoding}")

    channels = channels_by_encoding[encoding]
    row = np.frombuffer(msg.data, dtype=np.uint8)
    row_bytes = msg.step
    needed = row_bytes * msg.height
    if row.size < needed:
        raise ValueError(f"RGB image data 长度不足: got={row.size}, need={needed}")
    image = row[:needed].reshape(msg.height, row_bytes)
    image = image[:, : msg.width * channels].reshape(msg.height, msg.width, channels)

    if encoding == "rgb8":
        return image.copy()
    if encoding == "bgr8":
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if encoding == "rgba8":
        return cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    if encoding == "bgra8":
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    if encoding == "mono8":
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    raise ValueError(f"不支持的 RGB image encoding: {msg.encoding}")


def image_msg_to_depth_meters(msg):
    encoding = msg.encoding.lower()
    if encoding in ("16uc1", "mono16"):
        dtype = np.uint16
        bytes_per_pixel = 2
        scale = 1000.0
    elif encoding == "32fc1":
        dtype = np.float32
        bytes_per_pixel = 4
        scale = 1.0
    else:
        raise ValueError(f"不支持的 depth image encoding: {msg.encoding}")

    row = np.frombuffer(msg.data, dtype=dtype)
    row_values = msg.step // bytes_per_pixel
    needed = row_values * msg.height
    if row.size < needed:
        raise ValueError(f"depth image data 长度不足: got={row.size}, need={needed}")
    depth = row[:needed].reshape(msg.height, row_values)
    depth = depth[:, : msg.width].astype(np.float32)
    return depth / scale


class RealSenseQwenSam2FoundationPoseNode(Node):
    def __init__(self, args):
        super().__init__("realsense_qwen_sam2_foundationpose")
        self.args = args
        self.color_image = None
        self.depth_image = None
        self.cam_k = None
        self.initialized = False
        self.processing = False
        self.last_init_failure_time = 0.0
        self.frame_count = 0
        self.video_writer = None
        self.video_size = None

        self.tmp_dir = Path(args.tmp_dir)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)

        self.pose_pub = self.create_publisher(PoseStamped, args.pose_topic, 10)
        self.create_subscription(Image, args.color_topic, self.color_callback, 10)
        self.create_subscription(Image, args.depth_topic, self.depth_callback, 10)
        self.create_subscription(CameraInfo, args.camera_info_topic, self.camera_info_callback, 10)

        self.mesh, self.to_origin, self.bbox_3d = self.load_mesh(args.mesh_path)
        self.scorer = ScorePredictor()
        self.refiner = PoseRefinePredictor()
        self.glctx = dr.RasterizeCudaContext()
        self.estimator = FoundationPose(
            model_pts=self.mesh.vertices,
            model_normals=self.mesh.vertex_normals,
            mesh=self.mesh,
            scorer=self.scorer,
            refiner=self.refiner,
            glctx=self.glctx,
        )

        self.get_logger().info(f"订阅 RGB topic: {args.color_topic}")
        self.get_logger().info(f"订阅 depth topic: {args.depth_topic}")
        self.get_logger().info(f"订阅 camera_info topic: {args.camera_info_topic}")
        self.get_logger().info(f"mesh: {args.mesh_path}, apply_scale={args.apply_scale}")

    def load_mesh(self, mesh_path):
        mesh_path = Path(mesh_path)
        if not mesh_path.exists():
            raise FileNotFoundError(f"mesh 不存在: {mesh_path}")

        mesh = trimesh.load(str(mesh_path))
        if isinstance(mesh, trimesh.Scene):
            mesh = mesh.dump(concatenate=True)
        mesh.apply_scale(self.args.apply_scale)
        mesh.vertices = np.asarray(mesh.vertices, dtype=np.float32)

        if self.args.force_apply_color:
            mesh = trimesh_add_pure_colored_texture(
                mesh, color=np.array(self.args.apply_color), resolution=10
            )

        to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
        to_origin = np.asarray(to_origin, dtype=np.float32)
        extents = np.asarray(extents, dtype=np.float32)
        bbox_3d = np.stack([-extents / 2, extents / 2], axis=0).reshape(2, 3)
        bbox_3d = np.asarray(bbox_3d, dtype=np.float32)
        return mesh, to_origin, bbox_3d

    def camera_info_callback(self, msg):
        if self.cam_k is None:
            self.cam_k = np.array(msg.k, dtype=np.float32).reshape(3, 3)
            self.get_logger().info(f"相机内参 K 初始化:\n{self.cam_k}")

    def color_callback(self, msg):
        try:
            self.color_image = image_msg_to_rgb(msg)
        except Exception as exc:
            self.get_logger().error(f"RGB 转换失败: {exc}")

    def depth_callback(self, msg):
        try:
            depth = image_msg_to_depth_meters(msg)
            depth[(depth < self.args.min_depth) | (depth > self.args.max_depth) | ~np.isfinite(depth)] = 0.0
            self.depth_image = depth
        except Exception as exc:
            self.get_logger().error(f"depth 转换失败: {exc}")
            return

        self.process_frame()

    def process_frame(self):
        if self.processing:
            return
        if self.color_image is None or self.depth_image is None or self.cam_k is None:
            return

        self.processing = True
        try:
            color = self.color_image.copy()
            depth = np.ascontiguousarray(self.depth_image.copy(), dtype=np.float32)
            h, w = color.shape[:2]
            if depth.shape[:2] != (h, w):
                depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_NEAREST)
                depth = np.ascontiguousarray(depth, dtype=np.float32)

            if not self.initialized:
                now = time.monotonic()
                if now - self.last_init_failure_time < self.args.retry_init_interval:
                    return
                self.initialize_pose(color, depth)
            else:
                self.track_pose(color, depth)
        except Exception as exc:
            if not self.initialized:
                self.last_init_failure_time = time.monotonic()
            self.get_logger().error(f"处理帧失败: {exc}")
        finally:
            self.processing = False

    def initialize_pose(self, color, depth):
        self.get_logger().info("开始第一帧初始化：Qwen bbox -> SAM2 mask -> FoundationPose register")
        init_color_path = self.tmp_dir / "init_color.png"
        init_mask_path = self.tmp_dir / "init_mask.png"
        init_bbox_path = self.tmp_dir / "init_bbox.png"
        cv2.imwrite(str(init_color_path), cv2.cvtColor(color, cv2.COLOR_RGB2BGR))

        bbox_xywh = self.request_qwen_bbox(init_color_path, color.shape[:2])
        self.get_logger().info(f"Qwen bbox [x,y,w,h]: {bbox_xywh}")

        if self.args.save_init_debug:
            cv2.imwrite(str(init_bbox_path), draw_bbox(color, bbox_xywh, str(bbox_xywh)))
            self.get_logger().info(f"bbox 调试图: {init_bbox_path}")

        self.request_sam2_mask(init_color_path, bbox_xywh, init_mask_path)
        mask = mask_to_uint8(init_mask_path)
        if np.count_nonzero(mask) == 0:
            raise ValueError("SAM2 返回空 mask，无法初始化 FoundationPose。")
        self.get_logger().info(f"SAM2 mask: {init_mask_path}, area={int(np.count_nonzero(mask))}")

        self.estimator.register(
            K=np.ascontiguousarray(self.cam_k, dtype=np.float32),
            rgb=color,
            depth=depth,
            ob_mask=mask,
            iteration=self.args.est_refine_iter,
        )
        self.initialized = True
        self.frame_count = 1
        self.get_logger().info("FoundationPose 初始化完成，后续帧进入 track_one。")

    def request_qwen_bbox(self, image_path, image_shape):
        h, w = image_shape
        text_input = (
            f"{self.args.object_name}\n"
            "请只输出一个锚框，格式必须是 (x1,y1,x2,y2)，坐标范围使用 0 到 1000 的整数。"
        )
        payload = {"image_paths": [str(image_path)], "text_input": text_input}
        response = requests.post(self.args.qwen_url, json=payload, timeout=self.args.request_timeout)
        if response.status_code != 200:
            raise RuntimeError(f"Qwen 请求失败: {response.status_code}, {response.text}")
        output = response.json().get("output", "")
        return parse_qwen_bbox(output, h, w)

    def request_sam2_mask(self, image_path, bbox_xywh, output_mask_path):
        payload = {
            "frame_path": str(image_path),
            "bbox_xywh": [int(v) for v in bbox_xywh],
            "output_mask_path": str(output_mask_path),
        }
        response = requests.post(self.args.sam2_url, json=payload, timeout=self.args.request_timeout)
        if response.status_code != 200:
            raise RuntimeError(f"SAM2 请求失败: {response.status_code}, {response.text}")

    def track_pose(self, color, depth):
        pose = self.estimator.track_one(
            rgb=color,
            depth=depth,
            K=np.ascontiguousarray(self.cam_k, dtype=np.float32),
            iteration=self.args.track_refine_iter,
        )
        pose = pose.reshape(4, 4)
        center_pose = pose @ np.linalg.inv(self.to_origin)
        self.publish_pose(center_pose)
        self.frame_count += 1

        if self.args.display or self.args.record_path:
            vis = self.make_visualization(color, center_pose)
            self.write_record_frame(vis)

        if self.args.display:
            cv2.imshow("Qwen+SAM2+FoundationPose RealSense", vis[..., ::-1])
            key = cv2.waitKey(1) & 0xFF
            if key == ord("r"):
                self.initialized = False
                self.get_logger().warn("收到按键 r，将在下一帧重新执行 Qwen+SAM2 初始化。")
            elif key in (ord("q"), 27):
                self.get_logger().info("收到退出按键。")
                rclpy.shutdown()

        if self.frame_count % 30 == 0:
            t = center_pose[:3, 3]
            self.get_logger().info(f"frame={self.frame_count}, pose_t=({t[0]:.3f}, {t[1]:.3f}, {t[2]:.3f})")

    def make_visualization(self, color, center_pose):
        vis = draw_posed_3d_box(self.cam_k, img=color.copy(), ob_in_cam=center_pose, bbox=self.bbox_3d)
        vis = draw_xyz_axis(
            vis,
            ob_in_cam=center_pose,
            scale=0.1,
            K=self.cam_k,
            thickness=3,
            transparency=0,
            is_input_rgb=True,
        )
        return vis

    def write_record_frame(self, vis_rgb):
        if not self.args.record_path:
            return

        h, w = vis_rgb.shape[:2]
        if self.video_writer is None:
            record_path = Path(self.args.record_path)
            if record_path.parent:
                record_path.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.video_size = (w, h)
            self.video_writer = cv2.VideoWriter(str(record_path), fourcc, self.args.record_fps, self.video_size)
            if not self.video_writer.isOpened():
                raise RuntimeError(f"无法打开视频写入器: {record_path}")
            self.get_logger().info(f"开始录制可视化视频: {record_path}, fps={self.args.record_fps}, size={self.video_size}")

        if (w, h) != self.video_size:
            vis_rgb = cv2.resize(vis_rgb, self.video_size, interpolation=cv2.INTER_LINEAR)
        self.video_writer.write(cv2.cvtColor(vis_rgb, cv2.COLOR_RGB2BGR))

    def close(self):
        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None
            self.get_logger().info(f"视频已保存: {self.args.record_path}")

    def publish_pose(self, pose):
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.args.frame_id
        msg.pose.position.x = float(pose[0, 3])
        msg.pose.position.y = float(pose[1, 3])
        msg.pose.position.z = float(pose[2, 3])
        quat = Rotation.from_matrix(pose[:3, :3]).as_quat()  # xyzw
        msg.pose.orientation.x = float(quat[0])
        msg.pose.orientation.y = float(quat[1])
        msg.pose.orientation.z = float(quat[2])
        msg.pose.orientation.w = float(quat[3])
        self.pose_pub.publish(msg)


def main():
    args = parse_args()
    rclpy.init()
    node = None
    try:
        node = RealSenseQwenSam2FoundationPoseNode(args)
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        cv2.destroyAllWindows()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
