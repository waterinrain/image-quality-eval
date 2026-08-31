"""客观图像质量指标（纯 numpy 实现，零第三方视觉库依赖）。

指标清单：
- psnr        : 峰值信噪比（相对原图，越高越好）
- ssim        : 结构相似度（相对原图，越高越好，0~1）
- lap_var     : 拉普拉斯方差（衡量锐度/模糊，越高越"锐"）
- high_freq   : 高频能量 = |原图 - 高斯平滑图| 的均值（对模糊下降、对噪声上升）
- rms_contrast: 均方根对比度（像素标准差，对对比度退化敏感）
"""
from __future__ import annotations

import numpy as np
from PIL import Image

METRIC_NAMES = ["psnr", "ssim", "lap_var", "high_freq", "rms_contrast"]


def _to_gray(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("L"), dtype=np.float32)


def _gauss_kernel_1d(size: int = 11, sigma: float = 1.5) -> np.ndarray:
    ax = np.arange(-(size // 2), size // 2 + 1, dtype=np.float32)
    g = np.exp(-(ax ** 2) / (2 * sigma ** 2))
    return g / g.sum()


def _separable_convolve(arr: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """可分离高斯卷积：先沿行再沿列。"""
    out = np.apply_along_axis(lambda r: np.convolve(r, kernel, mode="same"), 1, arr)
    return np.apply_along_axis(lambda r: np.convolve(r, kernel, mode="same"), 0, out)


def psnr(ref: np.ndarray, deg: np.ndarray) -> float:
    mse = np.mean((ref - deg) ** 2)
    if mse < 1e-10:
        return 100.0
    return float(10 * np.log10(255.0 ** 2 / mse))


def ssim(ref: np.ndarray, deg: np.ndarray, window: int = 11) -> float:
    """简化 SSIM：高斯窗口的亮度/对比度/结构项，C1/C2 取论文常数。"""
    k = _gauss_kernel_1d(window, 1.5)
    mu_ref = _separable_convolve(ref, k)
    mu_deg = _separable_convolve(deg, k)
    mu_ref_sq, mu_deg_sq = mu_ref ** 2, mu_deg ** 2
    mu_mul = mu_ref * mu_deg
    sigma_ref_sq = _separable_convolve(ref ** 2, k) - mu_ref_sq
    sigma_deg_sq = _separable_convolve(deg ** 2, k) - mu_deg_sq
    sigma_cross = _separable_convolve(ref * deg, k) - mu_mul
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    num = (2 * mu_mul + c1) * (2 * sigma_cross + c2)
    den = (mu_ref_sq + mu_deg_sq + c1) * (sigma_ref_sq + sigma_deg_sq + c2)
    return float(np.mean(num / np.maximum(den, 1e-10)))


def lap_var(img: np.ndarray) -> float:
    """拉普拉斯方差：对模糊/锐度敏感的经典无参考指标。"""
    lap = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
    # 用可分离方式近似：先做卷积的边界补齐
    padded = np.pad(img, 1, mode="edge")
    out = np.zeros_like(img)
    for di in range(3):
        for dj in range(3):
            out += lap[di, dj] * padded[di : di + img.shape[0], dj : dj + img.shape[1]]
    return float(out.var())


def high_freq(img: np.ndarray) -> float:
    """高频能量：原图与高斯平滑之差。纹理本身有高频，退化会系统性改变它。"""
    smooth = _separable_convolve(img, _gauss_kernel_1d(11, 2.0))
    return float(np.mean(np.abs(img - smooth)))


def rms_contrast(img: np.ndarray) -> float:
    return float(img.std())


def compute_metrics(src: Image.Image, deg: Image.Image) -> dict[str, float]:
    """计算退化图相对原图的所有客观指标。"""
    ref_g = _to_gray(src)
    deg_g = _to_gray(deg)
    return {
        "psnr": round(psnr(ref_g, deg_g), 2),
        "ssim": round(ssim(ref_g, deg_g), 4),
        "lap_var": round(lap_var(deg_g), 1),
        "high_freq": round(high_freq(deg_g), 3),
        "rms_contrast": round(rms_contrast(deg_g), 1),
    }
