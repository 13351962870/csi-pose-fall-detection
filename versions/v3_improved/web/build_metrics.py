# -*- coding: utf-8 -*-
"""预计算两个模型在 UT-HAR 测试集上的完整评估指标，写入 web/metrics.json。

页面「模型能力」页签直接读取该文件，避免每次请求都跑一遍测试集。
用法（项目根目录）::

    .venv\\Scripts\\python.exe web\\build_metrics.py
"""
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src import config, dataset, metrics  # noqa: E402
from src.models import build_model, count_parameters  # noqa: E402

WEB_DIR = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(ROOT, "checkpoints")
OUT_PATH = os.path.join(WEB_DIR, "metrics.json")

CLASS_CN = {
    "lie down": "躺下",
    "fall": "跌倒",
    "walk": "走路",
    "pickup": "捡起",
    "run": "跑步",
    "sit down": "坐下",
    "stand up": "站起",
}

MODELS = ["lenet", "mobilelite"]
DISPLAY = {"lenet": "LeNetCNN", "mobilelite": "MobileLiteCNN"}


def main():
    device = torch.device("cpu")
    _, _, test_loader = dataset.load_ut_har(batch_size=256)
    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "split": "UT-HAR test",
        "device": str(device),
        "classes": [{"name": c, "cn": CLASS_CN.get(c, c)} for c in config.UT_HAR_CLASSES],
        "models": {},
    }

    for name in MODELS:
        ckpt = os.path.join(CKPT_DIR, f"{name}_uthar.pt")
        model = build_model(name, config.NUM_CLASSES).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device))
        model.eval()

        y_true, y_pred = [], []
        latencies = []
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs = inputs.to(device)
                t0 = time.perf_counter()
                logits = model(inputs)
                latencies.append((time.perf_counter() - t0) / max(1, inputs.size(0)) * 1000)
                y_pred.append(logits.argmax(1).cpu().numpy())
                y_true.append(labels.numpy())

        y_true = np.concatenate(y_true)
        y_pred = np.concatenate(y_pred)
        cm = metrics.confusion_matrix(y_true, y_pred, config.NUM_CLASSES)
        accuracy = float(np.trace(cm) / cm.sum())
        per_class = metrics.per_class_report(cm)
        fall = metrics.fall_binary_report(y_true, y_pred)

        payload["models"][name] = {
            "name": DISPLAY[name],
            "params": int(count_parameters(model)),
            "accuracy": accuracy,
            "per_class": [
                {
                    "class": r["class"],
                    "cn": CLASS_CN.get(r["class"], r["class"]),
                    "precision": r["precision"],
                    "recall": r["recall"],
                    "f1": r["f1"],
                    "support": r["support"],
                }
                for r in per_class
            ],
            "fall": fall,
            "confusion": cm.tolist(),
            "samples": int(cm.sum()),
            "latency_ms": float(np.mean(latencies)),
        }
        print(f"{DISPLAY[name]}: acc={accuracy:.4f} 跌倒召回={fall['fall_recall']:.3f} "
              f"F1={fall['fall_f1']:.3f} 参数={payload['models'][name]['params']:,}")

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print("已写入:", OUT_PATH)


if __name__ == "__main__":
    main()
