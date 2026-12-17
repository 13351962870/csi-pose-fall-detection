# -*- coding: utf-8 -*-
"""用 v3 权重在测试集上重算混淆矩阵与跌倒专项指标，供 PPT 引用。

运行（在 versions/v3_improved 目录下）：
    $env:CSI_ROOT="D:\基于CSI的人体姿态与跌倒检测研究"
    D:\基于CSI的人体姿态与跌倒检测研究\.venv\Scripts\python.exe versions\_bench\v3_confusion.py
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
V3 = os.path.join(os.path.dirname(HERE), "v3_improved")
sys.path.insert(0, V3)
os.chdir(V3)
os.environ.setdefault("CSI_ROOT", os.path.dirname(os.path.dirname(V3)))

from src import config, dataset  # noqa: E402
from src.models import build_model, count_parameters  # noqa: E402

CKPT = os.path.join(V3, "checkpoints")
out = {}
_, _, test_loader = dataset.load_ut_har(config.BATCH_SIZE, aug=False)

for name in ("mobilelite", "lenet"):
    model = build_model(name, config.NUM_CLASSES)
    model.load_state_dict(torch.load(os.path.join(CKPT, f"{name}_uthar.pt"), map_location="cpu"))
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in test_loader:
            y_pred.append(model(x).argmax(1).numpy())
            y_true.append(y.numpy())
    yt, yp = np.concatenate(y_true), np.concatenate(y_pred)
    cm = np.zeros((7, 7), dtype=int)
    for t, p in zip(yt, yp):
        cm[t, p] += 1
    tp = int(cm[1, 1]); fn = int(cm[1].sum() - tp); fp = int(cm[:, 1].sum() - tp)
    out[name] = {
        "acc": round(float((yt == yp).mean()), 4),
        "params": int(count_parameters(model)),
        "confusion": cm.tolist(),
        "fall": {"tp": tp, "fn": fn, "fp": fp,
                 "recall": round(tp / (tp + fn), 4),
                 "precision": round(tp / (tp + fp), 4) if tp + fp else 0.0,
                 "false_alarm_rate": round(fp / (fp + int(cm.sum() - cm[1].sum())), 4)},
    }
    print(name, out[name]["acc"], out[name]["fall"])

json.dump(out, open(os.path.join(HERE, "v3_confusion.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("saved", os.path.join(HERE, "v3_confusion.json"))
