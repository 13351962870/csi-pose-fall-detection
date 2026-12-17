# -*- coding: utf-8 -*-
"""用 v4 权重重算 web/metrics.json（模型能力页与自测口径都读这份文件）。

口径说明（很重要，别弄混）：
    - 线上默认单模型跑的是**幅度流**（1 通道），权重在 checkpoints_1ch；
    - 双通道（幅度+多普勒）权重在 checkpoints，作为对照与融合成员；
    - 三流融合 = mobilelite_1ch + lenet_1ch + lenet_2ch 的概率加权平均，
      权重由 bench/fusion_eval.py 在验证集上网格搜索得到，这里是原样复用。
"""
import json
import os
import sys
import time

import numpy as np
import torch

VERSION_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, VERSION_DIR)

from src import config, dataset, metrics  # noqa: E402
from src.models import build_model, count_parameters  # noqa: E402

AMP_DIR = os.environ.get("CSI_CKPT_1CH") or os.path.join(VERSION_DIR, "checkpoints_1ch")
DUAL_DIR = os.environ.get("CSI_CKPT_DUAL") or os.path.join(VERSION_DIR, "checkpoints")
BENCH_DIR = os.path.join(VERSION_DIR, "bench")
OUT = os.path.join(VERSION_DIR, "web", "metrics.json")

# 类别中文名（与页面 CLASS_CN 一致）
CLASS_CN = {
    "lie down": "躺下", "fall": "跌倒", "walk": "走路", "pickup": "捡起",
    "run": "跑步", "sit down": "坐下", "stand up": "站起",
}


def evaluate(model, loader, device, ch):
    """在测试集上跑一遍，返回 (y_true, y_pred, 单样本延迟 ms)。ch 决定切几个通道喂进去。"""
    model.eval()
    yt, yp = [], []
    n, t0 = 0, time.perf_counter()
    with torch.no_grad():
        for x, y in loader:
            x = x[:, :ch].to(device)
            out = model(x)
            n += x.size(0)
            yp.append(out.argmax(1).cpu().numpy())
            yt.append(y.cpu().numpy())
    return np.concatenate(yt), np.concatenate(yp), (time.perf_counter() - t0) * 1000 / max(1, n)


def report(name, display, yt, yp, ms, params):
    cm = metrics.confusion_matrix(yt, yp, config.NUM_CLASSES)
    acc = float(np.trace(cm) / cm.sum())
    fb = metrics.fall_binary_report(yt, yp)
    per_class = metrics.per_class_report(cm)
    # 每个类补中文名，前端 F1 条直接读 cn，避免出现 undefined
    for row in per_class:
        row["cn"] = CLASS_CN.get(row["class"], row["class"])
    print(f"{name}: acc={acc:.4f} params={params:,} fall_recall={fb['fall_recall']:.3f}")
    return {
        "name": display,
        "params": int(params),
        "accuracy": acc,
        "per_class": per_class,
        "fall": fb,
        "confusion": cm.tolist(),
        "samples": int(len(yt)),
        "latency_ms": round(ms, 3),
    }


def load_variant(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return {"accuracy": d["accuracy"], "fall_recall": d["fall"]["fall_recall"],
            "params": d["params"], "epochs": d["epochs"]}


def main():
    device = torch.device("cpu")
    _, _, test_loader = dataset.load_ut_har(256, aug=False, channels=2)
    out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "split": "test",
        "device": "cpu",
        "classes": config.UT_HAR_CLASSES,
        "channels": list(config.CHANNELS),
        "wireless": config.WIRELESS,
        "models": {},
        "variants": {},
    }

    # 1) 线上单模型：幅度流（1 通道）
    for name, display in (("lenet", "LeNetCNN·幅度流"), ("mobilelite", "MobileLiteCNN·幅度流")):
        m = build_model(name, config.NUM_CLASSES, in_channels=1)
        m.load_state_dict(torch.load(os.path.join(AMP_DIR, f"{name}_uthar.pt"), map_location=device))
        m.eval()
        yt, yp, ms = evaluate(m, test_loader, device, 1)
        out["models"][name] = report(name, display, yt, yp, ms, count_parameters(m))

    # 2) 三流融合：权重来自 bench/fusion_eval.json（验证集选，测试集只报数）
    fpath = os.path.join(BENCH_DIR, "fusion_eval.json")
    if os.path.exists(fpath):
        with open(fpath, encoding="utf-8") as f:
            weights = json.load(f)["fusion"]["weights"]
        members, used, params = [], [], 0
        for arch, ch, ckdir in (("mobilelite", 1, AMP_DIR), ("lenet", 1, AMP_DIR), ("lenet", 2, DUAL_DIR)):
            key = f"{arch}_{ch}ch"
            if key not in weights:
                continue
            m = build_model(arch, config.NUM_CLASSES, in_channels=ch)
            m.load_state_dict(torch.load(os.path.join(ckdir, f"{arch}_uthar.pt"), map_location=device))
            m.eval()
            members.append((m, ch, weights[key]))
            used.append({"model": key, "weight": weights[key]})
            params += int(count_parameters(m))

        yt, yp, n, t0 = [], [], 0, time.perf_counter()
        with torch.no_grad():
            for x, y in test_loader:
                acc = None
                for m, ch, wi in members:
                    p = torch.softmax(m(x[:, :ch]), 1) * wi
                    acc = p if acc is None else acc + p
                yp.append(acc.argmax(1).numpy())
                yt.append(y.cpu().numpy())
                n += x.size(0)
        ms = (time.perf_counter() - t0) * 1000 / max(1, n)
        entry = report("fusion", "三流融合", np.concatenate(yt), np.concatenate(yp), ms, params)
        entry["members"] = used
        out["models"]["fusion"] = entry

    # 3) 单/双通道对照（答辩用的消融表）
    for name in ("lenet", "mobilelite"):
        v1 = load_variant(os.path.join(BENCH_DIR, f"v4_eval_{name}_1ch.json"))
        v2 = load_variant(os.path.join(BENCH_DIR, f"v4_eval_{name}_2ch.json"))
        if v1 or v2:
            out["variants"][name] = {"single_channel": v1, "dual_channel": v2}

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("写出", OUT)


if __name__ == "__main__":
    main()
