"""视觉大模型打分器：调用 Ollama 上的多模态模型（如 qwen2.5vl:3b）。

对每张图给出 1~10 的整体质量分（整数），作为"模型主观判分器"，
与客观指标做对比：检验模型打分是否随退化等级单调下降。
"""
from __future__ import annotations

import base64
import io
import json
import re
import time
import urllib.request

from PIL import Image

DEFAULT_MODEL = "qwen2.5vl:3b"
OLLAMA_URL = "http://127.0.0.1:11434/api/generate"

PROMPT = (
    "请对这张图片做质量评估。先观察图片，再按以下维度打分（每项 1-10 的整数，10 为完美）：\n"
    "清晰度：图像细节是否锐利、有无模糊\n"
    "噪声水平：有无颗粒感或噪点\n"
    "色彩保真：颜色是否自然、对比度是否合适\n"
    "最后输出 JSON，格式如：{\"清晰度\": 8, \"噪声\": 7, \"色彩\": 6}，不要输出其他内容。"
)


def _encode_image(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _parse_score(text: str) -> float | None:
    """从模型输出的 JSON 里解析三维打分，返回整体质量（三维均值）。

    若输出不是 JSON（如模型拒绝回答），返回 None（计入失败样例）。
    只提取 1~10 范围内的三个数字：清晰度、噪声、色彩。
    """
    nums = [int(d) for d in re.findall(r"\d+", text) if 1 <= int(d) <= 10]
    if len(nums) < 3:
        return None
    # 噪声是"越低越好"，先反转再与清晰度/色彩平均
    clarity, noise, color = nums[:3]
    noise_inv = 11 - noise
    return round((clarity + noise_inv + color) / 3, 2)


class VisionJudge:
    """通过 Ollama /api/generate 调用多模态模型，单图打分。"""

    def __init__(self, model: str = DEFAULT_MODEL, timeout: float = 300.0):
        self.model = model
        self.timeout = timeout

    def score(self, img: Image.Image) -> tuple[float | None, float]:
        payload = {
            "model": self.model,
            "prompt": PROMPT,
            "images": [_encode_image(img)],
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": 128},
        }
        req = urllib.request.Request(
            OLLAMA_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        elapsed = time.time() - t0
        text = data.get("response", "")
        return _parse_score(text), round(elapsed, 1)


def model_available(model: str = DEFAULT_MODEL) -> bool:
    """探测模型是否已下载（ollama list 语义的轻量替代）。"""
    try:
        req = urllib.request.Request(
            "http://127.0.0.1:11434/api/tags", method="GET"
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return any(m["name"].split(":")[0] == model.split(":")[0]
                   for m in data.get("models", []))
    except Exception:
        return False
