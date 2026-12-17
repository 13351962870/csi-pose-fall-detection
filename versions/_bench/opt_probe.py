# -*- coding: utf-8 -*-
"""两个不需要重训的优化探针：
1) 置信度标定（temperature scaling）：验证集拟合 T，测测试集 ECE/NLL 前后变化
2) 推理形态对比：eager / torch.jit.trace / 动态量化(int8 Linear) 的单样本延迟与模型体积
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

from src import config, dataset
from src.models import build_model

torch.set_num_threads(4)
CKPT = os.path.join(config.ROOT_DIR, "checkpoints")


def get_logits(model, loader):
    lg, ys = [], []
    with torch.no_grad():
        for x, y in loader:
            lg.append(model(x).numpy())
            ys.append(y.numpy())
    return np.concatenate(lg), np.concatenate(ys)


def nll(logits, y, T=1.0):
    z = logits / T
    z = z - z.max(1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(1, keepdims=True))
    return float(-logp[np.arange(len(y)), y].mean())


def ece(probs, y, bins=15):
    conf = probs.max(1)
    pred = probs.argmax(1)
    acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    total = len(y)
    e = 0.0
    for i in range(bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.sum() == 0:
            continue
        e += m.sum() / total * abs(acc[m].mean() - conf[m].mean())
    return float(e), float(conf.mean())


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def bench(model, tag, n=200):
    x = torch.randn(1, 1, 250, 90)
    with torch.no_grad():
        model(x)
        ts = []
        for _ in range(n):
            t0 = time.perf_counter()
            model(x)
            ts.append((time.perf_counter() - t0) * 1000)
    ts = np.array(ts)
    return {"tag": tag, "p50_ms": round(float(np.percentile(ts, 50)), 3),
            "p95_ms": round(float(np.percentile(ts, 95)), 3),
            "mean_ms": round(float(ts.mean()), 3)}


def main():
    out = sys.argv[1]
    _, val_loader, test_loader = dataset.load_ut_har(batch_size=256)
    res = {}
    for name in ("lenet", "mobilelite"):
        model = build_model(name, config.NUM_CLASSES)
        model.load_state_dict(torch.load(os.path.join(CKPT, f"{name}_uthar.pt"), map_location="cpu"))
        model.eval()
        lv, yv = get_logits(model, val_loader)
        lt, yt = get_logits(model, test_loader)

        grid = np.arange(0.5, 3.001, 0.01)
        nlls = [nll(lv, yv, t) for t in grid]
        T = float(grid[int(np.argmin(nlls))])

        p0, p1 = softmax(lt), softmax(lt / T)
        e0, c0 = ece(p0, yt)
        e1, c1 = ece(p1, yt)
        acc = float((lt.argmax(1) == yt).mean())

        # 推理形态
        eager = bench(model, "eager")
        traced = torch.jit.trace(model, torch.randn(1, 1, 250, 90))
        jit = bench(traced, "jit.trace")
        try:
            q = torch.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
            qb = bench(q, "dynamic_int8")
        except Exception as e:  # noqa: BLE001
            qb = {"tag": "dynamic_int8", "error": str(e)}

        def size_mb(m):
            import io
            b = io.BytesIO()
            torch.save(m.state_dict(), b)
            return round(b.tell() / 1024 / 1024, 3)

        res[name] = {
            "accuracy": round(acc, 4),
            "temperature": round(T, 2),
            "ece_before": round(e0, 4), "ece_after": round(e1, 4),
            "conf_before": round(c0, 4), "conf_after": round(c1, 4),
            "nll_before": round(nll(lt, yt, 1.0), 4), "nll_after": round(nll(lt, yt, T), 4),
            "speed": [eager, jit, qb],
            "size_mb": {"eager": size_mb(model), "jit": size_mb(traced),
                        "int8": size_mb(q) if "error" not in qb else None},
        }
        print(f'{name}: acc={acc*100:.2f}% T={T:.2f} ECE {e0*100:.2f}%->{e1*100:.2f}% '
              f'conf {c0:.3f}->{c1:.3f} | eager {eager["p50_ms"]}ms jit {jit["p50_ms"]}ms '
              f'int8 {qb.get("p50_ms")}ms | size {res[name]["size_mb"]}')
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()
