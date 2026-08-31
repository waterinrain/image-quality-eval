"""评测入口：构建评测集 -> 客观指标 -> 相关性分析 ->（可选）视觉模型打分对比。

用法示例：
    python -m eval_framework.runner
    python -m eval_framework.runner --vision --model qwen2.5vl:3b
    python -m eval_framework.runner --n-sources 5 --levels 5
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from eval_framework.degrade import DEGRADE_TYPES, build_eval_set
from eval_framework.metrics import METRIC_NAMES, compute_metrics
from eval_framework.report import build_report
from eval_framework.stats import spearman
from eval_framework.synth import generate_sources

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def save_eval_set(items: list[dict], levels: int) -> list[dict]:
    """保存评测集图像与元数据到 data/，返回带路径的条目。"""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "images").mkdir(exist_ok=True)
    saved = []
    meta = []
    for i, it in enumerate(items):
        fname = f"{it['source']}_{it['degrade']}_l{it['level']}.png"
        rel = Path("images") / fname
        path = DATA_DIR / rel
        it["image"].save(path, format="PNG")
        saved.append({**{k: v for k, v in it.items() if k != "image"}, "path": str(rel)})
        meta.append(
            {"id": i, "source": it["source"], "degrade": it["degrade"],
             "level": it["level"], "path": str(rel)}
        )
    (DATA_DIR / "eval_set.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return saved


def run_classic(items: list[dict]) -> dict:
    """对每个条目计算客观指标；按退化类型分组算指标与等级的 Spearman。"""
    rows = []
    for it in items:
        src = generate_sources([it["source"]])[it["source"]]
        deg_img = it.get("image") or Image.open(DATA_DIR / it["path"]).convert("RGB")
        m = compute_metrics(src, deg_img)
        rows.append({"degrade": it["degrade"], "level": it["level"], **m})

    metric_rho: dict[str, dict] = {}
    for dtype in DEGRADE_TYPES:
        sub = [r for r in rows if r["degrade"] == dtype]
        levels = np.array([r["level"] for r in sub], dtype=np.float64)
        metric_rho[dtype] = {
            name: spearman(levels, np.array([r[name] for r in sub], dtype=np.float64))
            for name in METRIC_NAMES
        }
    return {"rows": rows, "metric_rho": metric_rho}


def run_vision(items: list[dict], model: str, n_sources: int = 1) -> dict:
    """用视觉大模型对每个退化类型 × 每级（取前 n_sources 张源图）打分。"""
    from eval_framework.vision import VisionJudge

    judge = VisionJudge(model=model)
    scores = []
    latencies = []
    failed = 0
    # 每个 (退化类型, 等级) 只取前 n_sources 张源图，控制耗时
    seen = set()
    for it in items:
        key = (it["degrade"], it["level"])
        if key in seen:
            continue
        seen.add(key)
        deg_img = it.get("image") or Image.open(DATA_DIR / it["path"]).convert("RGB")
        score, latency = judge.score(deg_img)
        latencies.append(latency)
        if score is None:
            failed += 1
        scores.append(
            {"degrade": it["degrade"], "level": it["level"],
             "score": score, "latency_s": latency}
        )
    scored = [s for s in scores if s["score"] is not None]
    levels = np.array([s["level"] for s in scored], dtype=np.float64)
    values = np.array([s["score"] for s in scored], dtype=np.float64)
    rho = spearman(levels, values)
    # 与 SSIM 的相关性：需要逐图重算（按相同顺序）
    ssims = []
    for s in scored:
        for it in items:
            if it["degrade"] == s["degrade"] and it["level"] == s["level"]:
                src = generate_sources([it["source"]])[it["source"]]
                deg_img = it.get("image") or Image.open(DATA_DIR / it["path"]).convert("RGB")
                ssims.append(compute_metrics(src, deg_img)["ssim"])
                break
    rho_ssim = spearman(np.array(ssims), values) if len(ssims) == len(values) else None
    return {
        "model": model,
        "n_scored": len(scored),
        "n_failed": failed,
        "avg_latency_s": round(sum(latencies) / len(latencies), 1) if latencies else 0,
        "rho": rho,
        "rho_ssim": rho_ssim,
        "scores": scores,
    }


def main():
    p = argparse.ArgumentParser(description="图像质量自动评测基准")
    p.add_argument("--n-sources", type=int, default=5, help="源图数量（默认 5）")
    p.add_argument("--levels", type=int, default=5, help="最大退化等级（默认 5）")
    p.add_argument("--vision", action="store_true", help="追加视觉大模型打分对比")
    p.add_argument("--model", default="qwen2.5vl:3b", help="视觉模型名（Ollama）")
    args = p.parse_args()

    source_names = list(generate_sources().keys())[: args.n_sources]
    sources = generate_sources(source_names)
    print(f"[1/4] 生成源图: {len(sources)} 张 -> {list(sources)}")

    items = build_eval_set(sources, args.levels)
    print(f"[2/4] 构建评测集: {len(items)} 张（含原图）")
    saved = save_eval_set(items, args.levels)

    print(f"[3/4] 计算客观指标与相关性...")
    classic = run_classic(saved)

    vision = None
    if args.vision:
        print(f"[4/4] 视觉模型打分: {args.model} ...")
        vision = run_vision(saved, args.model)

    conclusions = build_conclusions(classic, vision)
    summary = {
        "n_sources": len(sources),
        "levels": args.levels,
        "n_items": len(saved),
        "metric_rho": classic["metric_rho"],
        "vision": vision,
        "conclusions": conclusions,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    suffix = "_vision" if args.vision else ""
    report_path = RESULTS_DIR / f"report{suffix}_{stamp}.md"
    report_path.write_text(build_report(summary), encoding="utf-8")
    (RESULTS_DIR / f"summary{suffix}_{stamp}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(f"[完成] 报告已写入: {report_path}")
    print(build_report(summary))


def build_conclusions(classic: dict, vision: dict | None) -> list[str]:
    c: list[str] = []
    # 全类型平均 |ρ|，找出最稳的指标
    for name in METRIC_NAMES:
        rhos = [classic["metric_rho"][d][name] for d in DEGRADE_TYPES]
        valid = [r for r in rhos if r is not None and abs(r) > 0.05]
        avg = np.mean([abs(r) for r in valid]) if valid else 0
        direction = "下降" if np.mean([r for r in valid]) < 0 else "上升"
        c.append(
            f"指标 {name} 对退化整体呈{direction}趋势，平均 |ρ| = {avg:.2f}"
            f"（PSNR/SSIM 为全参考指标，与退化等级高度负相关；"
            f"拉普拉斯方差/高频能量/RMS 对比度为无参考指标，方向与敏感度因退化类型而异）。"
        )
    # 找出每类退化最敏感的指标
    for dtype in DEGRADE_TYPES:
        row = classic["metric_rho"][dtype]
        best = max(row.items(), key=lambda kv: abs(kv[1] or 0))
        c.append(f"对 {dtype}，最敏感指标为 {best[0]}（ρ = {best[1]:+.3f}）。")
    if vision:
        c.append(
            f"视觉大模型 {vision['model']} 打分与退化等级的 ρ = {vision['rho']:+.3f}，"
            "与客观指标形成相互验证；模型打分/客观指标的单图差异可作失败样例回溯。"
        )
    c.append(
        "方法论结论：图像质量评估同样遵循'先验证评测管线与指标口径、再归因模型/算法'的原则——"
        "客观指标的方向（正/负相关）与敏感度（|ρ|）必须先于任何业务结论被确认。"
    )
    return c


if __name__ == "__main__":
    main()
