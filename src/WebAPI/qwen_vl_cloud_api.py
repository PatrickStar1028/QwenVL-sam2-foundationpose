import argparse
import base64
import mimetypes
import os
from pathlib import Path
from typing import List

import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from openai import OpenAI
from pydantic import BaseModel


DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen-vl-plus"


def _image_to_data_url(image_path: str) -> str:
    path = Path(image_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    mime_type = mimetypes.guess_type(path.name)[0] or "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


class CloudQwenVLModel:
    def __init__(self, api_key: str, base_url: str, model: str, timeout: float):
        if not api_key:
            raise ValueError("Missing API key. Set DASHSCOPE_API_KEY or QWEN_API_KEY.")
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
        self.model = model

    def infer(self, image_paths: List[str], text: str) -> List[str]:
        content = [
            {
                "type": "image_url",
                "image_url": {"url": _image_to_data_url(image_path)},
            }
            for image_path in image_paths
        ]
        content.append(
            {
                "type": "text",
                "text": (
                    f"{text}\n"
                    "只输出一个锚框，格式必须是 (x1,y1,x2,y2)，坐标范围使用 0 到 1000 的整数。"
                ),
            }
        )

        completion = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": content}],
            temperature=0,
            max_tokens=128,
        )
        return [completion.choices[0].message.content]


app = FastAPI(title="Cloud Qwen-VL Web API")


class Message(BaseModel):
    image_paths: List[str]
    text_input: str


@app.post("/qwen2_vl")
async def generate_bounding_box(message: Message):
    try:
        output_text = qwen_vl_model.infer(
            image_paths=message.image_paths,
            text=message.text_input,
        )
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

    return {"output": output_text}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the cloud Qwen-VL Web API")
    parser.add_argument("--model", type=str, default=os.getenv("QWEN_VL_MODEL", DEFAULT_MODEL))
    parser.add_argument("--base_url", type=str, default=os.getenv("QWEN_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument(
        "--api_key",
        type=str,
        default=os.getenv("DASHSCOPE_API_KEY") or os.getenv("QWEN_API_KEY"),
    )
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--port", type=int, default=9003)
    args = parser.parse_args()

    qwen_vl_model = CloudQwenVLModel(
        api_key=args.api_key,
        base_url=args.base_url,
        model=args.model,
        timeout=args.timeout,
    )

    uvicorn.run(app, host="127.0.0.1", port=args.port)
