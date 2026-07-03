import argparse
import os
import sys
from typing import List

import cv2
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse, Response
from PIL import Image
from pydantic import BaseModel


DEFAULT_SAM2_ROOT = "/home/robot/GraspGenX/ext/sam2"
DEFAULT_CHECKPOINT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../sam2/checkpoints/sam2.1_hiera_b+.pt")
)
DEFAULT_CONFIG = "configs/sam2.1/sam2.1_hiera_b+.yaml"


class SAM2Model:
    def __init__(self, sam2_root: str, config: str, checkpoint_path: str, device: str):
        sam2_root = os.path.abspath(sam2_root)
        if sam2_root not in sys.path:
            sys.path.insert(0, sam2_root)

        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        model = build_sam2(config, ckpt_path=checkpoint_path, device=device)
        self.predictor = SAM2ImagePredictor(model)
        self.device = device

    def segment(self, image_rgb: np.ndarray, bbox_xyxy: List[float]) -> np.ndarray:
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError("The input image should have 3 RGB channels.")

        box = np.asarray(bbox_xyxy, dtype=np.float32)
        with torch.inference_mode():
            self.predictor.set_image(image_rgb)
            masks, scores, _ = self.predictor.predict(
                box=box,
                multimask_output=True,
            )

        best_idx = int(np.argmax(scores))
        return masks[best_idx].astype(np.uint8)


app = FastAPI(title="SAM2 Web API")


class Message(BaseModel):
    frame_path: str
    bbox_xywh: List[int]
    output_mask_path: str


def _segment_message(message: Message) -> Response:
    frame = Image.open(message.frame_path).convert("RGB")
    image_rgb = np.array(frame)
    x, y, w, h = message.bbox_xywh
    bbox_xyxy = [x, y, x + w, y + h]

    mask = sam2_model.segment(image_rgb, bbox_xyxy)
    mask_uint8 = (mask * 255).astype(np.uint8)

    output_dir = os.path.dirname(message.output_mask_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    cv2.imwrite(message.output_mask_path, mask_uint8)

    return Response(
        content="Mask generated successfully",
        media_type="text/plain",
        status_code=200,
    )


@app.post("/sam2")
async def segment_image_sam2(message: Message):
    try:
        return _segment_message(message)
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/hq_sam")
async def segment_image_hq_sam_compat(message: Message):
    try:
        return _segment_message(message)
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the SAM2 Web API")
    parser.add_argument("--sam2_root", type=str, default=DEFAULT_SAM2_ROOT)
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint_path", type=str, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--port", type=int, default=9002)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    sam2_model = SAM2Model(
        sam2_root=args.sam2_root,
        config=args.config,
        checkpoint_path=args.checkpoint_path,
        device=args.device,
    )

    uvicorn.run(app, host="127.0.0.1", port=args.port)
