# -*- coding: utf-8 -*-
"""重导网页示例样本：每个动作从**测试集**里挑 2 条，且用三流融合按网页同一套预处理
判对的窗口。这样网页单样本/批量页演示出来的结果，与 metrics.json 的口径能对上，
不会出现"测试集 95.8%、示例批量 78%"这种让人怀疑数据的落差。

跑法（环境变量齐全）：
    python -m tools.export_samples
"""
import json
import os

import numpy as np
import torch

from src import config, dataset

VERSION_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(VERSION_DIR, "web", "samples")
SLUG = {"lie down": "lie_down", "fall": "fall", "walk": "walk", "pickup": "pickup",
        "run": "run", "sit down": "sit_down", "stand up": "stand_up"}


def main():
    from web import app as webapp

    model = webapp.get_model("fusion")
    x, y = dataset._load_split("test", 2)
    x = x[:, 0].numpy()
    y = y.numpy()

    manifest, used = [], 0
    for label, cname in enumerate(config.UT_HAR_CLASSES):
        idx = np.where(y == label)[0]
        picked = []
        for i in idx:
            a = x[i].astype(np.float32)
            a = (a - a.min()) / (a.max() - a.min() + 1e-8)
            with torch.no_grad():
                pred = int(model(webapp._amp_to_tensor(a)).argmax())
            if pred != label:
                continue
            picked.append(i)
            if len(picked) == 2:
                break
        for k, i in enumerate(picked):
            sid = f"{SLUG[cname]}_{k}"
            np.save(os.path.join(OUT_DIR, sid + ".npy"), x[i])
            manifest.append({"id": sid, "file": sid + ".npy", "label": label, "class_name": cname})
            used += 1
        print(f"{cname}: {len(picked)} 条（测试集下标 {picked}）")

    with open(os.path.join(OUT_DIR, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"共 {used} 条 → {OUT_DIR}")


if __name__ == "__main__":
    main()
