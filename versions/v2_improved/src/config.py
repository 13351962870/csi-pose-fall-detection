# -*- coding: utf-8 -*-
"""全局配置：路径、类别、超参数。"""
import os

# 项目根目录：优先读环境变量 CSI_ROOT（版本目录运行时指向数据根），否则按本文件位置推两级
# 本文件位于 <代码根>/src/config.py，上一级即代码根；v2 放在 versions 下时用 CSI_ROOT 指回数据根
ROOT_DIR = os.environ.get("CSI_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT_DIR, "Data")

# UT-HAR 类别顺序（与官方数据集标签 0~6 一一对应）
UT_HAR_CLASSES = [
    "lie down",   # 0 躺下
    "fall",       # 1 跌倒（重点检测类）
    "walk",       # 2 走路
    "pickup",     # 3 捡起
    "run",        # 4 跑步
    "sit down",   # 5 坐下
    "stand up",   # 6 站起
]

FALL_LABEL = 1  # 跌倒类别在 UT-HAR 中的编号

# 跌倒判定阈值（连续监测与告警共用）。0.5 为原默认值；验证集扫描显示
# MobileLite 用 0.4 可在召回不变的前提下降误报，见 versions/_bench/threshold.json
FALL_THRESHOLD = 0.5

# 张量尺寸：1 通道 × 250 时间片 × 90 子载波
INPUT_SHAPE = (1, 250, 90)
NUM_CLASSES = len(UT_HAR_CLASSES)

# 训练超参数（初版默认值，命令行可覆盖）
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
DEFAULT_EPOCHS = 30
RANDOM_SEED = 42
