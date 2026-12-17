# -*- coding: utf-8 -*-
"""v3 评测：精度、每类召回、跌倒专项、窗口平移鲁棒性、参数量。"""
import json
import os
import sys

import numpy as np
import torch

from src import config, dataset
from src.models import build_model, count_parameters

torch.set_num_threads(4)
NAMES = ["lie", "fall", "walk", "pickup", "run", "sit", "stand"]


def shift(x, k):
    if k == 0:
        return x
    if k > 0:
        return torch.cat([x[:, :, k:, :], x[:, :, -1:, :].repeat(1, 1, k, 1)], dim=2)
    k = -k
    return torch.cat([x[:, :, :1, :].repeat(1, 1, k, 1), x[:, :, :-k, :]], dim=2)


def main():
    ckpt_dir = sys.argv[1]
    out_path = sys.argv[2]
    _, _, test_loader = dataset.load_ut_har(batch_size=256, aug=False)
    X = torch.cat([b[0] for b in test_loader])
    Y = torch.cat([b[1] for b in test_loader]).numpy()
    res = {}
    for name in ("lenet", "mobilelite"):
        p = os.path.join(ckpt_dir, f"{name}_uthar.pt")
        if not os.path.exists(p):
            print("跳过（无权重）:", p)
            continue
        m = build_model(name, config.NUM_CLASSES)
        m.load_state_dict(torch.load(p, map_location="cpu"))
        m.eval()
        with torch.no_grad():
            logits = m(X)
            prob = torch.softmax(logits, 1).numpy().argmax(1)
        per = {}
        for c in range(7):
            mask = Y == c
            per[NAMES[c]] = {"n": int(mask.sum()),
                             "recall": round(float((prob[mask] == c).mean()), 4)}
        sh = {}
        for k in (-50, -25, 25, 50):
            with torch.no_grad():
                pr = m(shift(X, k)).argmax(1).numpy()
            sh[str(k)] = {"acc": round(float((pr == Y).mean()), 4),
                          "fall_recall": round(float((pr[Y == 1] == 1).mean()), 4)}
        acc = float((prob == Y).mean())
        res[name] = {"acc": round(acc, 4), "params": count_parameters(m),
                     "per_class": per, "shift": sh,
                     "size_kb": round(os.path.getsize(p) / 1024, 1)}
        print(f"{name}: acc={acc*100:.2f}% params={count_parameters(m):,} "
              f"size={res[name]['size_kb']}KB shift最差={min(v['acc'] for v in sh.values())*100:.2f}%")
        print("  弱类:", sorted(per.items(), key=lambda kv: kv[1]["recall"])[:2])
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("saved", out_path)


if __name__ == "__main__":
    main()
