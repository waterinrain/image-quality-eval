# 图像质量自动评测基准（image-quality-eval）

面向"图像/视频质量评估"场景的**可复现自动评测小项目**：合成多样化源图 → 施加可控退化（模糊/噪声/JPEG 压缩/对比度）构造带真值等级的评测集 → 用纯 numpy 客观指标（PSNR/SSIM/拉普拉斯方差/高频能量/RMS 对比度）自动判分 → Spearman 相关性验证"哪个指标最能反映哪种退化" → 可选接入 Ollama 视觉大模型（qwen2.5vl）打分做对比。

## 快速开始

```bash
pip install -r requirements.txt

# 经典客观指标版（零网络、纯本地）
python -m eval_framework.runner

# 追加视觉大模型打分对比（需先 ollama pull qwen2.5vl:3b）
python -m eval_framework.runner --vision
```

## 结构

```
eval_framework/
  synth.py    生成 5 类合成源图（渐变/几何/噪声纹理/色块/条纹）
  degrade.py  4 类可控退化 × 0~N 级（0 = 原图，真值等级）
  metrics.py  纯 numpy 客观指标实现
  stats.py    Spearman / Kendall 秩相关
  vision.py   Ollama 多模态模型打分器（qwen2.5vl）
  runner.py   主入口
  report.py   Markdown 报告生成
data/        评测集图像与元数据（自动生成）
results/     报告与原始数据
```

## 设计要点（也是面试可讲的点）

- **评测集构建可复现**：退化参数与等级严格单调，真值明确；元数据 JSON 保存，可直接扩展或替换为真实图片。
- **指标验证先行**：先算每个客观指标与真值等级的 Spearman ρ，确认指标方向与敏感度，再谈结论——与文本 LLM 评测中"指标异常先排查评测管线"的方法论一致。
- **客观 + 主观双判分**：客观指标（全参考 PSNR/SSIM + 无参考锐度/噪声）与视觉大模型打分相互验证，失败样例可回溯。
