# -*- coding: utf-8 -*-
"""问题13 的证据：用 v3 的 motion_energy 统计各类动作的"动作后能量比"。

输出每个类别的 energy_ratio 分布（后 125 帧 / 前 125 帧 的平均幅度变化之比），
用来判断 0.40 这个静止门控阈值能不能把跌倒和坐下/站起分开。
"""
import json
import os
import sys

import numpy as np
import torch

ROOT = os.environ["CSI_ROOT"]
sys.path.insert(0, os.path.join(ROOT, "versions", "v3_improved", "web"))
sys.path.insert(0, os.path.join(ROOT, "versions", "v3_improved"))

from app import motion_energy  # noqa: E402
from src import config, dataset  # noqa: E402

NAMES = ["lie", "fall", "walk", "pickup", "run", "sit", "stand"]


def main():
    _, _, test_loader = dataset.load_ut_har(batch_size=256, aug=False)
    X = torch.cat([b[0] for b in test_loader]).numpy()[:, 0, :, :]  # (N,250,90)
    Y = torch.cat([b[1] for b in test_loader]).numpy()
    out = {}
    ratios = []
    for x in X:
        h, t = motion_energy(x)
        ratios.append(t / h)
    ratios = np.array(ratios)
    for c in range(7):
        m = Y == c
        r = ratios[m]
        out[NAMES[c]] = {
            "n": int(m.sum()),
            "mean": round(float(r.mean()), 3),
            "median": round(float(np.median(r)), 3),
            "p25": round(float(np.percentile(r, 25)), 3),
            "p75": round(float(np.percentile(r, 75)), 3),
            "below_0.4": round(float((r <= 0.4).mean()), 3),
        }
    path = os.path.join(ROOT, "versions", "_bench", "gate.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"threshold": config.ENERGY_DROP_RATIO, "classes": out}, f,
                  ensure_ascii=False, indent=2)
    for k, v in out.items():
        print(f'{k:<8} mean={v["mean"]:.3f} 中位={v["median"]:.3f} '
              f'≤0.4占比={v["below_0.4"]*100:.1f}%  n={v["n"]}')
    print("saved", path)


if __name__ == "__main__":
    main()
