"""统计工具：Spearman 秩相关（纯 numpy 实现）。"""
from __future__ import annotations

import numpy as np


def _rankdata(arr: np.ndarray) -> np.ndarray:
    """给数组赋平均秩（并列取平均）。"""
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(len(arr), dtype=np.float64)
    ranks[order] = np.arange(1, len(arr) + 1, dtype=np.float64)
    # 处理并列：同一值取平均秩
    sorter = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[sorter]
    i = 0
    while i < len(sorted_vals):
        j = i
        while j + 1 < len(sorted_vals) and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        if j > i:
            avg = ranks[sorter[i : j + 1]].mean()
            ranks[sorter[i : j + 1]] = avg
        i = j + 1
    return ranks


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman 秩相关系数 ρ ∈ [-1, 1]。"""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if len(x) != len(y) or len(x) < 2:
        return float("nan")
    rx, ry = _rankdata(x), _rankdata(y)
    if np.all(rx == rx[0]) or np.all(ry == ry[0]):
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def kendall_tau(x: np.ndarray, y: np.ndarray) -> float:
    """Kendall's tau：成对一致性比例（简单 O(n^2) 实现，样本量小足够）。"""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    n = len(x)
    if n < 2:
        return float("nan")
    concordant = discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx, dy = x[i] - x[j], y[i] - y[j]
            if dx == 0 or dy == 0:
                continue
            if dx * dy > 0:
                concordant += 1
            else:
                discordant += 1
    total = concordant + discordant
    if total == 0:
        return float("nan")
    return float((concordant - discordant) / total)
