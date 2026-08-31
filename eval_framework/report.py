"""生成 Markdown 评测报告。"""
from __future__ import annotations

import time


def _fmt(rho: float | None) -> str:
    if rho is None:
        return "-"
    return f"{rho:+.3f}"


def build_report(summary: dict) -> str:
    lines = ["# 图像质量自动评测基准报告", ""]
    lines.append(f"- 评测时间：{time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"- 源图数量：{summary['n_sources']}")
    lines.append(f"- 退化等级：0~{summary['levels']}（0 = 原图）")
    lines.append(f"- 评测集规模：{summary['n_items']} 张")
    lines.append("")
    lines.append("## 一、客观指标 vs 退化等级（Spearman ρ）")
    lines.append("")
    lines.append("| 退化类型 | PSNR | SSIM | 拉普拉斯方差 | 高频能量 | RMS 对比度 |")
    lines.append("|---|---|---|---|---|---|")
    for dtype, row in summary["metric_rho"].items():
        lines.append(
            f"| {dtype} | {_fmt(row.get('psnr'))} | {_fmt(row.get('ssim'))} "
            f"| {_fmt(row.get('lap_var'))} | {_fmt(row.get('high_freq'))} "
            f"| {_fmt(row.get('rms_contrast'))} |"
        )
    lines.append("")
    lines.append("> 解读：ρ 越接近 ±1，该指标与退化等级单调关系越强。"
                 "负值 = 指标随退化下降（更符合直觉）；正值 = 指标随退化上升。")
    lines.append("")

    if summary.get("vision"):
        v = summary["vision"]
        lines.append("## 二、视觉大模型打分 vs 退化等级")
        lines.append("")
        lines.append(f"- 模型：{v['model']}")
        lines.append(f"- 打分张数：{v['n_scored']}（失败 {v['n_failed']}）")
        lines.append(f"- 平均单张耗时：{v['avg_latency_s']} s")
        lines.append(f"- 模型打分与退化等级的 Spearman ρ：{_fmt(v['rho'])}")
        lines.append(f"- 模型打分与 SSIM 的 Spearman ρ：{_fmt(v['rho_ssim'])}")
        lines.append("")
        lines.append("| 退化类型 | 等级 | 模型打分 |")
        lines.append("|---|---|---|")
        for r in v["scores"]:
            lines.append(f"| {r['degrade']} | {r['level']} | {r['score']} |")
        lines.append("")

    lines += [
        "## 三、指标设计结论",
        "",
        *[f"- {c}" for c in summary["conclusions"]],
        "",
        "## 四、说明",
        "",
        "- 退化等级为合成真值，仅在同类型退化内可比；跨类型比较需另行设计统一尺度。",
        "- 视觉大模型打分受模型能力与提示词影响，本报告仅作相对比较。",
        "- 所有指标为纯 numpy / Pillow 实现，无第三方视觉库依赖，结果可复现。",
    ]
    return "\n".join(lines)
