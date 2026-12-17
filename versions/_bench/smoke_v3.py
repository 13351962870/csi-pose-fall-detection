# -*- coding: utf-8 -*-
"""v3 快检：增强函数形状、类别权重、参数量、单轮耗时。"""
import time

import torch

from src import config, dataset
from src.models import build_model, count_parameters

torch.set_num_threads(4)

x = torch.rand(1, 250, 90)
for k in (-50, 0, 37):
    print("shift", k, tuple(dataset.random_shift(x, k).shape))
for r in (0.9, 1.0, 1.1):
    print("stretch", r, tuple(dataset.time_stretch(x, r).shape))

w = dataset.class_weights()
print("类权重:", {config.UT_HAR_CLASSES[i]: round(float(v), 3) for i, v in enumerate(w)})

for name in ("lenet", "mobilelite"):
    print(name, "参数:", f"{count_parameters(build_model(name)):,}")

tr, va, te = dataset.load_ut_har(64, aug=True)
print("批次数:", len(tr), "样本:", len(tr.dataset))
xb, yb = next(iter(tr))
print("单批形状:", tuple(xb.shape), "标签形状:", tuple(yb.shape))

m = build_model("mobilelite")
opt = torch.optim.Adam(m.parameters(), lr=1e-3)
crit = torch.nn.CrossEntropyLoss(weight=w)
t0 = time.time()
loss, acc = None, None
import src.train as T
loss, acc = T.run_epoch(m, tr, crit, torch.device("cpu"), opt)
print(f"MobileLite 单轮 {time.time()-t0:.1f}s loss={loss:.4f} acc={acc:.4f}")
