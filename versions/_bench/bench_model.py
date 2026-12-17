# -*- coding: utf-8 -*-
"""在指定代码根上评估两个模型：测试集指标、单次/稳态延迟、热力图形状。
用法：设置 PYTHONPATH=<代码根>，然后 python bench_model.py <输出json>
"""
import json
import os
import sys
import time

import numpy as np
import torch

torch.set_num_threads(4)

from src import config, dataset, metrics  # noqa: E402
from src.models import build_model  # noqa: E402


def eval_model(name, ckpt_dir):
    ckpt = os.path.join(ckpt_dir, f"{name}_uthar.pt")
    model = build_model(name, config.NUM_CLASSES)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.eval()
    _, _, test_loader = dataset.load_ut_har(batch_size=config.BATCH_SIZE)

    y_true, y_pred = [], []
    first_ms = None
    steady = []
    heat_shape = None
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to("cpu")
            t0 = time.perf_counter()
            logits = model(x)
            dt = (time.perf_counter() - t0) * 1000
            if first_ms is None:
                first_ms = dt
                steady.append(dt)
            else:
                steady.append(dt)
            probs = torch.softmax(logits, dim=1).numpy()
            y_pred.extend(probs.argmax(1).tolist())
            y_true.extend(y.numpy().tolist())
            if heat_shape is None:
                heat_shape = list(x[:, 0, :, :].numpy()[:, ::2, :].shape)

    cm = metrics.confusion_matrix(np.array(y_true), np.array(y_pred), config.NUM_CLASSES)
    acc = float(np.trace(cm) / cm.sum())
    fb = metrics.fall_binary_report(np.array(y_true), np.array(y_pred))
    per_class = metrics.per_class_report(cm)

    # 稳态：单样本 200 次，取分位数
    x1 = torch.randn(1, 1, 250, 90)
    with torch.no_grad():
        model(x1)  # warmup
        single = []
        for _ in range(200):
            t0 = time.perf_counter()
            model(x1)
            single.append((time.perf_counter() - t0) * 1000)
    single = np.array(single)

    return {
        "model": name,
        "params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "accuracy": acc,
        "fall_recall": fb["fall_recall"],
        "fall_precision": fb["fall_precision"],
        "fall_f1": fb["fall_f1"],
        "false_alarm_rate": fb["false_alarm_rate"],
        "tp": fb["tp"], "fn": fb["fn"], "fp": fb["fp"], "tn": fb["tn"],
        "confusion": cm.tolist(),
        "per_class": per_class,
        "batch_first_ms": round(first_ms, 2),
        "batch_mean_ms": round(float(np.mean(steady)), 2),
        "single_p50_ms": round(float(np.percentile(single, 50)), 2),
        "single_p95_ms": round(float(np.percentile(single, 95)), 2),
        "single_min_ms": round(float(single.min()), 2),
        "heat_shape": heat_shape,
        "test_n": int(len(y_true)),
    }


def main():
    out_path = sys.argv[1]
    ckpt_dir = os.path.join(config.ROOT_DIR, "checkpoints")
    res = {
        "code_root": os.path.dirname(os.path.dirname(os.path.abspath(__file__))) if False else os.environ.get("CSI_CODE_ROOT", ""),
        "root_dir": config.ROOT_DIR,
        "models": {},
    }
    for name in ("lenet", "mobilelite"):
        res["models"][name] = eval_model(name, ckpt_dir)
        m = res["models"][name]
        print(f'{name}: acc={m["accuracy"]*100:.2f}% recall={m["fall_recall"]*100:.1f}% '
              f'f1={m["fall_f1"]:.3f} far={m["false_alarm_rate"]*100:.1f}% '
              f'p50={m["single_p50_ms"]}ms first={m["batch_first_ms"]}ms heat={m["heat_shape"]}')
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("saved", out_path)


if __name__ == "__main__":
    main()
