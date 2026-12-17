# -*- coding: utf-8 -*-
"""阈值扫描：在验证集上扫跌倒判定阈值，按“召回不低于基线”选阈值，再到测试集验证。
用法：PYTHONPATH=<代码根> python threshold_scan.py <输出json>
"""
import json
import os
import sys

import numpy as np
import torch

from src import config, dataset
from src.models import build_model

torch.set_num_threads(4)


def probs_of(name, split_loader, ckpt_dir):
    model = build_model(name, config.NUM_CLASSES)
    model.load_state_dict(torch.load(os.path.join(ckpt_dir, f"{name}_uthar.pt"), map_location="cpu"))
    model.eval()
    ps, ys = [], []
    with torch.no_grad():
        for x, y in split_loader:
            p = torch.softmax(model(x), 1).numpy()
            ps.append(p)
            ys.append(y.numpy())
    return np.concatenate(ps), np.concatenate(ys)


def stats(probs, y, thr):
    pred_idx = probs.argmax(1)
    pred_fall = (pred_idx == config.FALL_LABEL) & (probs[:, config.FALL_LABEL] >= thr)
    true_fall = y == config.FALL_LABEL
    tp = int((pred_fall & true_fall).sum())
    fn = int((~pred_fall & true_fall).sum())
    fp = int((pred_fall & ~true_fall).sum())
    tn = int((~pred_fall & ~true_fall).sum())
    recall = tp / max(tp + fn, 1)
    precision = tp / max(tp + fp, 1)
    far = fp / max(fp + tn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return {"thr": round(thr, 2), "recall": round(recall, 4), "precision": round(precision, 4),
            "f1": round(f1, 4), "far": round(far, 4), "tp": tp, "fn": fn, "fp": fp, "tn": tn}


def main():
    out = sys.argv[1]
    ckpt_dir = os.path.join(config.ROOT_DIR, "checkpoints")
    _, val_loader, test_loader = dataset.load_ut_har(batch_size=256)
    res = {}
    for name in ("lenet", "mobilelite"):
        pv, yv = probs_of(name, val_loader, ckpt_dir)
        pt, yt = probs_of(name, test_loader, ckpt_dir)
        base = stats(pv, yv, 0.0)          # 0 阈值 = 只按 argmax，等价于原口径
        rows = [stats(pv, yv, t / 100) for t in range(30, 95, 5)]
        cands = [r for r in rows if r["recall"] >= base["recall"] - 1e-9]
        best = min(cands, key=lambda r: (r["far"], -r["f1"])) if cands else base
        res[name] = {
            "val_base": base,
            "val_sweep": rows,
            "chosen_thr": best["thr"],
            "val_at_chosen": best,
            "test_at_0": stats(pt, yt, 0.0),
            "test_at_chosen": stats(pt, yt, best["thr"]),
        }
        t0, tc = res[name]["test_at_0"], res[name]["test_at_chosen"]
        print(f'{name}: val基线下 recall={base["recall"]:.3f} far={base["far"]:.4f} -> '
              f'阈值{best["thr"]}: val recall={best["recall"]:.3f} far={best["far"]:.4f} | '
              f'test far {t0["far"]:.4f}->{tc["far"]:.4f} recall {t0["recall"]:.3f}->{tc["recall"]:.3f} '
              f'fp {t0["fp"]}->{tc["fp"]}')
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()
