"""合成多样化源图：渐变、几何、噪声纹理、色块、条纹。

每类源图调用一次生成一张 256x256 RGB 图，用作后续退化的"干净底图"。
"""
from __future__ import annotations

import numpy as np
from PIL import Image

SIZE = 256


def _to_img(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


def _gradient() -> Image.Image:
    """横向渐变 + 对角叠加，形成柔和色彩过渡。"""
    x = np.linspace(0, 1, SIZE, dtype=np.float32)[None, :]
    y = np.linspace(0, 1, SIZE, dtype=np.float32)[:, None]
    r = (x * 200 + y * 40) % 256
    g = (y * 200 + (1 - x) * 60) % 256
    b = ((x + y) * 120) % 256
    return _to_img(np.stack([r, g, b], axis=-1))


def _geometry() -> Image.Image:
    """深蓝背景上的圆形/方块/线条，带强边缘与平坦区域。"""
    arr = np.zeros((SIZE, SIZE, 3), dtype=np.float32)
    arr[:, :] = (20, 40, 90)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    circle = (xx - 110) ** 2 + (yy - 90) ** 2 <= 42 ** 2
    arr[circle] = (240, 200, 60)
    arr[60:140, 160:220] = (220, 60, 60)
    arr[170:200, 30:230] = (60, 200, 160)
    return _to_img(arr)


def _noise_texture() -> Image.Image:
    """低分辨率随机噪声上采样平滑，得到自然纹理（模拟织物/墙面）。"""
    rng = np.random.default_rng(42)
    small = rng.uniform(0, 255, (32, 32, 3)).astype(np.float32)
    img = np.zeros((SIZE, SIZE, 3), dtype=np.float32)
    for c in range(3):
        img[:, :, c] = np.kron(
            small[:, :, c],
            np.ones((SIZE // 32, SIZE // 32), dtype=np.float32),
        )
    # 轻微平滑去块状感
    img = (img[::1] + np.roll(img, 1, 0) + np.roll(img, 1, 1)) / 3
    return _to_img(img)


def _color_blocks() -> Image.Image:
    """随机色块拼接，含平滑区域与锐利色块边界。"""
    rng = np.random.default_rng(7)
    arr = np.zeros((SIZE, SIZE, 3), dtype=np.float32)
    for i in range(4):
        for j in range(4):
            color = rng.uniform(30, 230, 3)
            arr[i * 64 : (i + 1) * 64, j * 64 : (j + 1) * 64] = color
    return _to_img(arr)


def _stripes() -> Image.Image:
    """斜向条纹，高频纹理 + 方向性结构。"""
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    band = ((xx + yy) // 32) % 2 == 0
    arr = np.zeros((SIZE, SIZE, 3), dtype=np.float32)
    arr[band] = (30, 30, 30)
    arr[~band] = (220, 215, 205)
    return _to_img(arr)


SOURCE_FACTORIES = {
    "gradient": _gradient,
    "geometry": _geometry,
    "noise_texture": _noise_texture,
    "color_blocks": _color_blocks,
    "stripes": _stripes,
}


def generate_sources(names: list[str] | None = None) -> dict[str, Image.Image]:
    """按名称生成源图；缺省生成全部。返回 {名称: 图像}。"""
    names = names or list(SOURCE_FACTORIES)
    return {n: SOURCE_FACTORIES[n]() for n in names}
