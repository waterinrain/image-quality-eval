"""可控退化：对源图施加 4 类退化 × 多级强度。

设计要点：退化等级是"真值"——等级 0 为原图（质量最高），等级越高退化越重。
退化参数与等级严格单调，便于用 Spearman 相关性验证"指标能否反映质量下降"。
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

DEGRADE_TYPES = ["gaussian_blur", "gaussian_noise", "jpeg", "contrast"]


class Degrader:
    """按退化类型与等级施加退化。level=0 恒为原图。"""

    def __init__(self, dtype: str):
        if dtype not in DEGRADE_TYPES:
            raise ValueError(f"未知退化类型: {dtype}，可选 {DEGRADE_TYPES}")
        self.dtype = dtype
        self.rng = np.random.default_rng(2026)

    def apply(self, img: Image.Image, level: int) -> Image.Image:
        if level <= 0:
            return img.copy()
        if self.dtype == "gaussian_blur":
            radius = level * 1.0  # level=1..5 -> 1..5 px
            return img.filter(ImageFilter.GaussianBlur(radius))
        if self.dtype == "gaussian_noise":
            sigma = level * 8.0  # 噪声标准差逐级增大
            arr = np.asarray(img, dtype=np.float32)
            noise = self.rng.normal(0, sigma, arr.shape)
            return Image.fromarray(
                np.clip(arr + noise, 0, 255).astype(np.uint8), "RGB"
            )
        if self.dtype == "jpeg":
            # JPEG 压缩质量逐级降低：quality = 90 - 15*level
            quality = max(5, 90 - 15 * level)
            buf = np.asarray(img, dtype=np.uint8)
            tmp = Image.fromarray(buf, "RGB")
            fd, tmp_path = tempfile.mkstemp(suffix=".jpg")
            os.close(fd)
            try:
                tmp.save(tmp_path, "JPEG", quality=quality)
                with Image.open(tmp_path) as j:
                    return j.convert("RGB").copy()
            finally:
                os.remove(tmp_path)
        if self.dtype == "contrast":
            # 对比度逐级降低（向均值压缩），同时轻微损失信息
            arr = np.asarray(img, dtype=np.float32)
            factor = max(0.0, 1.0 - 0.18 * level)
            mean = arr.mean(axis=(0, 1), keepdims=True)
            arr = mean + (arr - mean) * factor
            return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
        raise AssertionError("unreachable")


def build_eval_set(
    sources: dict[str, Image.Image],
    levels: int = 5,
) -> list[dict]:
    """构建评测集：对每张源图 × 每类退化 × 0..levels 级生成图像。

    返回条目列表，每项含元数据（源图、退化类型、等级、保存路径）。
    """
    items: list[dict] = []
    for src_name, src_img in sources.items():
        for dtype in DEGRADE_TYPES:
            degrader = Degrader(dtype)
            for level in range(levels + 1):  # 0..levels
                degraded = degrader.apply(src_img, level)
                items.append(
                    {
                        "source": src_name,
                        "degrade": dtype,
                        "level": level,
                        "image": degraded,
                    }
                )
    return items
