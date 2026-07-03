# RealTime Chain Package

This package contains the project files needed by the current realtime chain:

```text
RealSense RGB-D
  -> cloud Qwen-VL bbox service
  -> SAM2 mask service
  -> FoundationPose register
  -> FoundationPose track_one
  -> ROS2 PoseStamped publisher
```

## Included

- `src/realsense_qwen_sam2_foundationpose.py`: realtime ROS2 node.
- `src/WebAPI/qwen_vl_cloud_api.py`: cloud Qwen-VL bbox service.
- `src/WebAPI/sam2_api.py`: SAM2 bbox-to-mask service.
- `FoundationPose/`: FoundationPose source needed by the runtime.
- `sam2/checkpoints/sam2.1_hiera_b+.pt`: SAM2 checkpoint currently used by the local service, if present when packaged.
- `open_box_40x295x12/`: small sample mesh used by the current launch command.
- `requirements_realtime.txt`: pip dependencies and non-pip prerequisite notes.

Generated files, build directories, Python caches, `.git`, output videos/images,
and private startup notes containing local credentials are intentionally excluded.

## External Prerequisites

Install or prepare these outside pip:

- ROS2 Humble with `rclpy`, `sensor_msgs`, and `geometry_msgs`.
- RealSense ROS2 camera driver.
- CUDA/PyTorch-compatible NVIDIA driver.
- FoundationPose weights in `FoundationPose/weights`.
- Built FoundationPose CUDA/C++ extensions by running `bash FoundationPose/build_all.sh`.
- SAM2 source checkout. Start `src/WebAPI/sam2_api.py` with `--sam2_root /path/to/sam2`.
- A Qwen/DashScope API key in `DASHSCOPE_API_KEY` or `QWEN_API_KEY`.

## Basic Setup

```bash
cd FoundationPose-plus-plus
python -m pip install -r requirements_realtime.txt
cd FoundationPose
bash build_all.sh
```

If you use a conda/ROS mixed environment, source ROS2 and activate the conda
environment before starting the services.

## Start Services

Terminal 1, RealSense:

```bash
source /opt/ros/humble/setup.bash
ros2 launch realsense2_camera rs_launch.py \
  enable_rgbd:=true \
  enable_sync:=true \
  align_depth.enable:=true \
  enable_color:=true \
  enable_depth:=true \
  pointcloud.enable:=false \
  rgb_camera.color_profile:=640,480,30 \
  depth_module.depth_profile:=640,480,30
```

Terminal 2, Qwen-VL cloud bbox service:

```bash
export DASHSCOPE_API_KEY="your-api-key"
python src/WebAPI/qwen_vl_cloud_api.py \
  --api_key "$DASHSCOPE_API_KEY" \
  --base_url "https://dashscope.aliyuncs.com/compatible-mode/v1" \
  --model qwen-vl-plus \
  --port 9003
```

Terminal 3, SAM2 mask service:

```bash
python src/WebAPI/sam2_api.py \
  --sam2_root /path/to/sam2 \
  --checkpoint_path sam2/checkpoints/sam2.1_hiera_b+.pt \
  --port 9002 \
  --device cuda
```

Terminal 4, realtime FoundationPose node:

```bash
source /opt/ros/humble/setup.bash
python src/realsense_qwen_sam2_foundationpose.py \
  --mesh_path open_box_40x295x12/open_box_40x295x12.obj \
  --object_name "目标物体的中文描述" \
  --qwen_url http://127.0.0.1:9003/qwen2_vl \
  --sam2_url http://127.0.0.1:9002/sam2 \
  --color_topic /camera/camera/color/image_raw \
  --depth_topic /camera/camera/aligned_depth_to_color/image_raw \
  --camera_info_topic /camera/camera/color/camera_info \
  --apply_scale 1.0 \
  --est_refine_iter 10 \
  --track_refine_iter 3
```

Pose output is published to `/foundationpose/object_pose` as
`geometry_msgs/PoseStamped`.
