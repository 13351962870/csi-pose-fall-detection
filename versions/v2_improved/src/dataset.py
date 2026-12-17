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
from torch.utils.data import TensorDataset, DataLoader

from . import config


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


def load_ut_har(batch_size: int = config.BATCH_SIZE):
    """返回 train / val / test 三个 DataLoader。

    初版按官方划分训练、验证、测试。跨人员 / 跨房间的留出划分
    在泛化实验阶段再扩展（见 README「泛化实验」一节）。
    """
    x_train, y_train = _load_split("train")
    x_val, y_val = _load_split("val")
    x_test, y_test = _load_split("test")

    train_set = TensorDataset(x_train, y_train)
    val_set = TensorDataset(x_val, y_val)
    test_set = TensorDataset(x_test, y_test)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=256, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False)

    return train_loader, val_loader, test_loader


def dataset_summary():
    """打印各划分样本数与类别分布，便于核对数据是否就位。"""
    for split in ["train", "val", "test"]:
        x, y = _load_split(split)
        uniq, counts = np.unique(y.numpy(), return_counts=True)
        dist = {config.UT_HAR_CLASSES[i]: int(c) for i, c in zip(uniq, counts)}
        print(f"[{split}] samples={len(y)} shape={tuple(x.shape)}")
        print("        类别分布:", dist)
