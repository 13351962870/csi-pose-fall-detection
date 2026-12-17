# -*- coding: utf-8 -*-
"""UT-HAR CSI 数据集加载。

数据结构（与 SenseFi 预处理后的 UT-HAR 一致）::

    Data/UT_HAR/
        data/  X_train.csv  X_val.csv  X_test.csv   # npy 二进制，形状 (N, 250, 90)
        label/ y_train.csv  y_val.csv  y_test.csv    # npy 二进制，形状 (N,)

预处理：每个划分各自用该划分全部样本的全局 min/max 归一化到 [0,1]（不是逐样本，
见 _load_split），再 reshape 成 (N, 1, 250, 90) 供 CNN 输入。
"""
import os
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from . import config


def random_shift(x: torch.Tensor, k: int) -> torch.Tensor:
    """沿时间轴平移 k 帧（正数向前、负数向后），裁掉的部分用边缘帧填充。

    x: (1, 250, 90)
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


class CSIDataset(Dataset):
    """v3：可挂增强的 CSI 数据集。

    原实现直接用 TensorDataset，没有 __getitem__ 可插入任何变换，导致训练侧
    永远是"动作恰好居中"的理想切窗，而 web 端滑窗推理时动作位置是随机的。
    这里把随机平移 / 时间伸缩放在 __getitem__，只对训练集开启。
    """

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


def _load_split(split: str):
    """读取一个划分（train / val / test），返回 (x, y) 张量。"""
    data_path = os.path.join(config.DATA_DIR, "UT_HAR", "data", f"X_{split}.csv")
    label_path = os.path.join(config.DATA_DIR, "UT_HAR", "label", f"y_{split}.csv")

    with open(data_path, "rb") as f:
        data = np.load(f)
    data = data.reshape(len(data), 1, 250, 90).astype(np.float32)
    # min-max 归一化（整个划分共用一组极值；v2 起注释与实现对齐，不再写“逐样本”）
    dmin, dmax = data.min(), data.max()
    data = (data - dmin) / (dmax - dmin + 1e-8)

    with open(label_path, "rb") as f:
        label = np.load(f).astype(np.int64)

    return torch.from_numpy(data), torch.from_numpy(label)


def load_ut_har(batch_size: int = config.BATCH_SIZE, aug: bool = False):
    """返回 train / val / test 三个 DataLoader。

    初版按官方划分训练、验证、测试。跨人员 / 跨房间的留出划分
    在泛化实验阶段再扩展（见 README「泛化实验」一节）。

    aug=True 时训练集开启随机平移 / 时间伸缩（v3），验证与测试始终关闭。
    """
    x_train, y_train = _load_split("train")
    x_val, y_val = _load_split("val")
    x_test, y_test = _load_split("test")

    train_set = CSIDataset(x_train, y_train, aug=aug, seed=config.RANDOM_SEED)
    val_set = CSIDataset(x_val, y_val, aug=False)
    test_set = CSIDataset(x_test, y_test, aug=False)

    # v3：drop_last=False，3977 条不再丢掉尾部 9 条（原 62×64=3968）
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_set, batch_size=256, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False)

    return train_loader, val_loader, test_loader


def class_weights(num_classes: int = config.NUM_CLASSES) -> torch.Tensor:
    """v3：按训练集频次的 1/sqrt(f) 计算类别权重，给 CrossEntropyLoss 用。

    sit down / stand up 样本最少（测试集 40 / 31 条），不加权时这两类会被大类压住。
    """
    _, y_train = _load_split("train")
    freq = np.bincount(y_train.numpy(), minlength=num_classes).astype(np.float64)
    freq = np.maximum(freq, 1.0)
    w = 1.0 / np.sqrt(freq)
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


def dataset_summary():
    """打印各划分样本数与类别分布，便于核对数据是否就位。"""
    for split in ["train", "val", "test"]:
        x, y = _load_split(split)
        uniq, counts = np.unique(y.numpy(), return_counts=True)
        dist = {config.UT_HAR_CLASSES[i]: int(c) for i, c in zip(uniq, counts)}
        print(f"[{split}] samples={len(y)} shape={tuple(x.shape)}")
        print("        类别分布:", dist)
