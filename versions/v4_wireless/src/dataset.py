# -*- coding: utf-8 -*-
"""UT-HAR CSI 数据集加载（v4：双通道）。

数据结构（SenseFi 预处理后的 UT-HAR）::

    Data/UT_HAR/data/  X_train.csv  X_val.csv  X_test.csv   # npy 二进制，(N, 250, 90)
    Data/UT_HAR/label/ y_train.csv  y_val.csv  y_test.csv    # npy 二进制，(N,)

v4 在 v3 的单通道幅度之上加了一条「瞬时多普勒」通道：

  对每个子载波的幅度时间序列做解析信号变换（Hilbert），取其瞬时角频率
  f = Δφ / 2π。幅度序列的振荡频率就是人体运动引起的多普勒频移，
  所以这一通道本质上是"速度"的无线侧观测量：人动得越快，|f| 越大。

  说明（写进报告，不藏着）：UT-HAR 只公开了幅度、没有相位。等接入真实网卡
  （csi_capture.py 已能解析复数 CSI），这一通道可以直接换成硬件相位差的导数，
  形状与语义都不变，属于同一接口的两种数据源。
"""
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from . import config


def random_shift(x: torch.Tensor, k: int) -> torch.Tensor:
    """沿时间轴平移 k 帧（正数向前、负数向后），裁掉的部分用边缘帧填充。

    x: (C, 250, 90)，C=1 或 2 均可。
    """
    if k == 0:
        return x
    T = x.shape[1]
    k = max(-T + 1, min(T - 1, int(k)))
    if k > 0:
        pad = x[:, :1, :].expand(-1, k, -1)
        return torch.cat([x[:, k:, :], pad], dim=1)
    pad = x[:, -1:, :].expand(-1, -k, -1)
    return torch.cat([pad, x[:, : T + k, :]], dim=1)


def time_stretch(x: torch.Tensor, ratio: float) -> torch.Tensor:
    """沿时间轴做 ratio 倍伸缩，再插值回 250 帧（模拟动作快慢差异）。"""
    if abs(ratio - 1.0) < 1e-3:
        return x
    T = x.shape[1]
    new_t = max(2, int(round(T * ratio)))
    y = F.interpolate(x.unsqueeze(0), size=(new_t, x.shape[2]),
                      mode="bilinear", align_corners=False).squeeze(0)
    if new_t >= T:
        return y[:, :T, :]
    pad = y[:, -1:, :].expand(-1, T - new_t, -1)
    return torch.cat([y, pad], dim=1)


def doppler_channel(amp: np.ndarray, chunk: int = 128, gain: float = 2.0) -> np.ndarray:
    """从幅度 (N, 250, 90) 计算瞬时多普勒通道，输出同形状、裁到 [-1, 1]。

    做法：去均值 → 解析信号（FFT 单边谱）→ 相邻帧相位差 → 除以 2π（单位：周期/帧）。
    再做 3 帧平滑压掉逐帧抖动，乘 gain 后用 clip 截断——注意是**全局固定增益**，
    不能逐样本归一化：慢动作样本的瞬时频率本来就小，逐样本缩放会把噪声放大到 ±1，
    等于给模型喂了一张纯噪声图（v4 第一版训练崩到 14% 就是这个原因）。

    分块计算，避免一次性申请上 GB 的复数内存。
    """
    amp = np.asarray(amp, dtype=np.float32)
    out = np.empty_like(amp)
    n = amp.shape[1]
    # 解析信号频域权重：直流与奈奎斯特保留，正频率翻倍
    h = np.zeros(n, dtype=np.float32)
    h[0] = 1.0
    if n % 2 == 0:
        h[1: n // 2] = 2.0
        h[n // 2] = 1.0
    else:
        h[1: (n + 1) // 2] = 2.0
    for s in range(0, len(amp), chunk):
        block = amp[s: s + chunk]
        block = block - block.mean(axis=1, keepdims=True)
        spec = np.fft.fft(block, axis=1)
        analytic = np.fft.ifft(spec * h[None, :, None], axis=1)
        phase = np.angle(analytic).astype(np.float32)
        d = np.diff(phase, axis=1)
        d = np.concatenate([d[:, :1, :], d], axis=1) / (2 * np.pi)  # 周期/帧
        # 3 帧滑动平均（边界复制）
        padded = np.pad(d, ((0, 0), (1, 1), (0, 0)), mode="edge")
        d = (padded[:, :-2] + padded[:, 1:-1] + padded[:, 2:]) / 3.0
        out[s: s + chunk] = np.clip(d * gain, -1.0, 1.0)
    return out


def _cache_path(split: str, kind: str) -> str:
    return os.path.join(config.CACHE_DIR, f"uthar_{split}_{kind}.npy")


def _load_amp(split: str) -> np.ndarray:
    """读一个划分的幅度并做 min-max 归一化，返回 (N, 250, 90) float32。"""
    path = os.path.join(config.DATA_DIR, "UT_HAR", "data", f"X_{split}.csv")
    with open(path, "rb") as f:
        data = np.load(f)
    data = data.reshape(len(data), 250, 90).astype(np.float32)
    dmin, dmax = data.min(), data.max()
    return (data - dmin) / (dmax - dmin + 1e-8)


def _load_split(split: str, channels: int = 2):
    """返回 (x, y)：x 形状 (N, C, 250, 90)，y 为 int64 标签。

    双通道时把幅度与多普勒分别缓存成 .npy（首次约十几秒，之后秒开）。
    """
    os.makedirs(config.CACHE_DIR, exist_ok=True)
    amp_path = _cache_path(split, "amp")
    if os.path.exists(amp_path):
        amp = np.load(amp_path)
    else:
        amp = _load_amp(split)
        np.save(amp_path, amp)

    label_path = os.path.join(config.DATA_DIR, "UT_HAR", "label", f"y_{split}.csv")
    with open(label_path, "rb") as f:
        y = np.load(f).astype(np.int64)

    x = amp[:, None, :, :]
    if channels >= 2:
        dop_path = _cache_path(split, "dop")
        if os.path.exists(dop_path):
            dop = np.load(dop_path)
        else:
            dop = doppler_channel(amp)
            np.save(dop_path, dop)
        x = np.concatenate([x, dop[:, None, :, :]], axis=1)
    return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(y)


class CSIDataset(Dataset):
    """可挂增强的 CSI 数据集；增强只对训练集开启。"""

    def __init__(self, x: torch.Tensor, y: torch.Tensor, aug: bool = False, seed: int = 0):
        self.x, self.y, self.aug = x, y, aug
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.x[i]
        if self.aug:
            if self.rng.random() < 0.5:
                lo, hi = config.AUG_SHIFT
                x = random_shift(x, int(self.rng.integers(lo, hi + 1)))
            if self.rng.random() < 0.3:
                lo, hi = config.AUG_STRETCH
                x = time_stretch(x, float(self.rng.uniform(lo, hi)))
        return x, self.y[i]


def load_ut_har(batch_size: int = config.BATCH_SIZE, aug: bool = False,
                channels: int = config.INPUT_SHAPE[0]):
    """返回 train / val / test 三个 DataLoader。"""
    x_train, y_train = _load_split("train", channels)
    x_val, y_val = _load_split("val", channels)
    x_test, y_test = _load_split("test", channels)

    train_set = CSIDataset(x_train, y_train, aug=aug, seed=config.RANDOM_SEED)
    val_set = CSIDataset(x_val, y_val, aug=False)
    test_set = CSIDataset(x_test, y_test, aug=False)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_set, batch_size=256, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False)
    return train_loader, val_loader, test_loader


def class_weights(num_classes: int = config.NUM_CLASSES) -> torch.Tensor:
    """按训练集频次的 1/sqrt(f) 计算类别权重（sit down / stand up 受益最大）。"""
    label_path = os.path.join(config.DATA_DIR, "UT_HAR", "label", "y_train.csv")
    with open(label_path, "rb") as f:
        y = np.load(f).astype(np.int64)
    freq = np.bincount(y, minlength=num_classes).astype(np.float64)
    freq = np.maximum(freq, 1.0)
    w = 1.0 / np.sqrt(freq)
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


def early_window(x: torch.Tensor, progress: float) -> torch.Tensor:
    """取动作前 progress 比例的帧，尾部用最后一帧补齐回 250 帧。

    对应真实场景："事情发生到一半，系统此刻只看到了这些帧"。
    """
    T = x.shape[1]
    k = max(2, min(T, int(round(T * float(progress)))))
    head = x[:, :k, :]
    pad = head[:, -1:, :].expand(-1, T - k, -1)
    return torch.cat([head, pad], dim=1)


def dataset_summary():
    """打印各划分样本数与类别分布。"""
    for split in ["train", "val", "test"]:
        x, y = _load_split(split)
        uniq, counts = np.unique(y.numpy(), return_counts=True)
        dist = {config.UT_HAR_CLASSES[i]: int(c) for i, c in zip(uniq, counts)}
        print(f"[{split}] samples={len(y)} shape={tuple(x.shape)}")
        print("        类别分布:", dist)
