# -*- coding: utf-8 -*-
"""两个"不重训"的诊断探针：
1) 类别级指标：找出拖后腿的类（长尾/混淆对）
2) 窗口对齐鲁棒性：把测试样本整体平移 ±25/±50 帧（裁边+边缘填充），看精度掉多少
   → 量化"训练用的是理想切窗、真实流里动作位置随机"这一错配的代价
"""
import json
import os
import sys

import numpy as np
import torch

from src import config, dataset
from src.models import build_model

torch.set_num_threads(4)
NAMES = ["lie", "fall", "walk", "pickup", "run", "sit", "stand"]


def shift(x, k):
    if k == 0:
        return x
    if k > 0:  # 向前裁 k 帧，尾部用最后一帧填充
        pad = x[:, :, -1:, :].repeat(1, 1, k, 1)
        return torch.cat([x[:, :, k:, :], pad], dim=2)
    k = -k
    pad = x[:, :, :1, :].repeat(1, 1, k, 1)
    return torch.cat([pad, x[:, :, :-k, :]], dim=2)


def main():
    out = sys.argv[1]
    _, _, test_loader = dataset.load_ut_har(batch_size=256)
    X = torch.cat([b[0] for b in test_loader])
    Y = torch.cat([b[1] for b in test_loader]).numpy()
    res = {}
    for name in ("lenet", "mobilelite"):
        m = build_model(name, config.NUM_CLASSES)
        m.load_state_dict(torch.load(os.path.join(config.ROOT_DIR, "checkpoints", f"{name}_uthar.pt"),
                                     map_location="cpu"))
        m.eval()
        with torch.no_grad():
            base = m(X).argmax(1).numpy()
        per = {}
        for c in range(7):
            mask = Y == c
            recall = float((base[mask] == c).mean())
            prec = float((Y[base == c] == c).mean()) if (base == c).sum() else 0.0
            per[NAMES[c]] = {"n": int(mask.sum()), "recall": round(recall, 4), "precision": round(prec, 4)}
        sh = {}
        for k in (25, 50, -25, -50):
            with torch.no_grad():
                pred = m(shift(X, k)).argmax(1).numpy()
            sh[str(k)] = {"acc": round(float((pred == Y).mean()), 4),
                          "fall_recall": round(float((pred[Y == 1] == 1).mean()), 4)}
        res[name] = {"base_acc": round(float((base == Y).mean()), 4), "per_class": per, "shift": sh}
        print(name, res[name]["base_acc"], json.dumps(sh, ensure_ascii=False))
        print("  weak:", sorted(per.items(), key=lambda kv: kv[1]["recall"])[:3])
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()
