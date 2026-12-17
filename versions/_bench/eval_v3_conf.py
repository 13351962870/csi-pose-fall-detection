# -*- coding: utf-8 -*-
"""v3 补充评测：混淆矩阵 + 跌倒专项 precision/F1/误报率。"""
import json
import os
import sys

import numpy as np
import torch

from src import config, dataset
from src.models import build_model, count_parameters

torch.set_num_threads(4)
NAMES = ["lie", "fall", "walk", "pickup", "run", "sit", "stand"]


def main():
    ckpt_dir, out_path = sys.argv[1], sys.argv[2]
    _, _, test_loader = dataset.load_ut_har(batch_size=256, aug=False)
    X = torch.cat([b[0] for b in test_loader])
    Y = torch.cat([b[1] for b in test_loader]).numpy()
    res = {}
    for name in ("lenet", "mobilelite"):
        p = os.path.join(ckpt_dir, f"{name}_uthar.pt")
        m = build_model(name, config.NUM_CLASSES)
        m.load_state_dict(torch.load(p, map_location="cpu"))
        m.eval()
        with torch.no_grad():
            pred = m(X).argmax(1).numpy()
        cm = np.zeros((7, 7), dtype=int)
        for t, q in zip(Y, pred):
            cm[t, q] += 1
        per = []
        for c in range(7):
            tp = cm[c, c]
            fp = cm[:, c].sum() - tp
            fn = cm[c, :].sum() - tp
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            per.append({"class": NAMES[c], "precision": round(float(prec), 4),
                        "recall": round(float(rec), 4), "f1": round(float(f1), 4),
                        "support": int(cm[c, :].sum())})
        tp = cm[1, 1]
        fn = cm[1, :].sum() - tp
        fp = cm[:, 1].sum() - tp
        tn = cm.sum() - tp - fn - fp
        res[name] = {
            "acc": round(float((pred == Y).mean()), 4),
            "params": count_parameters(m),
            "confusion": cm.tolist(),
            "per_class": per,
            "fall": {"tp": int(tp), "fn": int(fn), "fp": int(fp), "tn": int(tn),
                     "recall": round(float(tp / (tp + fn)), 4),
                     "precision": round(float(tp / (tp + fp)), 4),
                     "f1": round(float(2 * tp / (2 * tp + fp + fn)), 4),
                     "false_alarm_rate": round(float(fp / (fp + tn)), 4)},
        }
        print(name, res[name]["acc"], res[name]["fall"], res[name]["confusion"])
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("saved", out_path)


if __name__ == "__main__":
    main()
