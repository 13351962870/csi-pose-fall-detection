# -*- coding: utf-8 -*-
"""v4 全局配置：路径、类别、无线链路元数据、超参数。

相对 v3 的变化：
  1. 输入从单通道幅度改为双通道（幅度 + 瞬时多普勒）；
  2. 补上无线链路元数据 WIRELESS，供网页「链路信息」与答辩口径使用；
  3. 新增提前预警相关的观测比例 EARLY_PROGRESS。
"""
import os

# 项目根目录：优先读环境变量 CSI_ROOT（版本目录运行时指向数据根），否则按本文件位置推两级
ROOT_DIR = os.environ.get("CSI_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 数据目录单独可用 CSI_DATA 指定：版本目录运行时把 ROOT 指向自身，数据仍留在项目根
DATA_DIR = os.environ.get("CSI_DATA") or os.path.join(ROOT_DIR, "Data")
CACHE_DIR = os.path.join(ROOT_DIR, "cache")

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

FALL_LABEL = 1

# 跌倒判定阈值（连续监测与告警共用）
FALL_THRESHOLD = 0.5

# 双通道：0=幅度，1=瞬时多普勒（解析信号相位的角频率，见 dataset.doppler_channel）
CHANNELS = ("amplitude", "doppler")
INPUT_SHAPE = (len(CHANNELS), 250, 90)
NUM_CLASSES = len(UT_HAR_CLASSES)

# 无线链路元数据（UT-HAR：Intel 5300 NIC，Linux 802.11n CSI Tool）
# 30 子载波组 × 3 接收天线对 = 90 路；每样本 250 个数据包。
WIRELESS = {
    "band": "5 GHz",
    "standard": "IEEE 802.11n (HT20)",
    "bandwidth_mhz": 20,
    "nic": "Intel 5300 (Linux 802.11n CSI Tool)",
    "tx_rx": "1 TX × 3 RX（3 个天线对）",
    "subcarriers": 30,
    "subcarrier_groups": 90,
    "packets_per_window": 250,
    "packet_rate_hz": 1000,  # Intel 5300 CSI Tool 典型值，250 帧 ≈ 0.25 s
    "scenario": "室内办公室，视距（LOS），6 名受试者",
    "window_seconds": 0.25,
}

# 训练超参数
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
DEFAULT_EPOCHS = 15
RANDOM_SEED = 42

# 数据增强
AUG_SHIFT = (-25, 25)
AUG_STRETCH = (0.95, 1.05)

# 连续监测：跌倒后静止判定门控
ENERGY_DROP_RATIO = 0.40

# 提前预警：只看到动作前 p 比例的帧，就要求给出类别概率
EARLY_PROGRESS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)

# 实体设备接入（UDP / HTTP）默认端口与密钥
INGEST_API_KEY = os.environ.get("CSI_API_KEY", "csi-demo-key")
UDP_PORT = 5601  # 与 Intel 5300 CSI Tool 默认 5500 错开，避免和真实采集器抢端口
