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

# v3 数据增强：时间轴随机平移幅度（帧）与时间伸缩倍率区间
# 首轮用 ±50 实测跌倒召回从 95.6% 掉到 86.7%，说明大幅平移会把"跌倒过程"移出窗口，
# 故收敛到 ±25 帧（覆盖实测中 −25 帧造成的掉点）
AUG_SHIFT = (-25, 25)
AUG_STRETCH = (0.95, 1.05)

# v3 连续监测：跌倒后静止判定，动作后能量 / 动作期能量 低于该比值才算真跌倒。
# 注意：UT-HAR 分段数据上七类能量比都在 0.98~1.01（见 _bench/gate.json），该门控
# 只对"跌倒后持续躺地"的实采连续流有意义，故 app.py 里默认关闭（需传 gate=true）。
ENERGY_DROP_RATIO = 0.40

