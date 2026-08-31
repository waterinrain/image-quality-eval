"""图像质量自动评测基准：合成退化评测集 + 客观指标 + 相关性分析。

用法示例：
    python -m eval_framework.runner                          # 仅经典客观指标
    python -m eval_framework.runner --vision                 # 追加视觉大模型打分对比
    python -m eval_framework.runner --n-sources 5 --levels 5 # 自定义规模
"""
from eval_framework.degrade import DEGRADE_TYPES, Degrader
from eval_framework.metrics import METRIC_NAMES, compute_metrics
from eval_framework.synth import generate_sources
from eval_framework.stats import spearman
