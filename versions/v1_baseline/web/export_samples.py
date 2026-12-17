# -*- coding: utf-8 -*-
"""从 UT-HAR 测试集导出单条 CSI 样本，供网页演示与上传测试。

输出::

    web/samples/<class_name>_<idx>.npy   # shape (250, 90)
    web/samples/manifest.json            # 样本清单（含真实标签）
"""
import json
import os
import sys

import numpy as np

# 让脚本能引用项目根的 src
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config  # noqa: E402

SAMPLE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples")
PER_CLASS = 2  # 每个动作导出几条


def main():
    x = np.load(os.path.join(config.DATA_DIR, "UT_HAR", "data", "X_test.csv"))
    y = np.load(os.path.join(config.DATA_DIR, "UT_HAR", "label", "y_test.csv"))
    x = x.reshape(len(x), 250, 90)

    os.makedirs(SAMPLE_DIR, exist_ok=True)
    manifest = []
    seen = {c: 0 for c in range(config.NUM_CLASSES)}

    for i, label in enumerate(y):
        if seen[label] >= PER_CLASS:
            continue
        idx = seen[label]
        seen[label] += 1
        cls_name = config.UT_HAR_CLASSES[label].replace(" ", "_")
        fname = f"{cls_name}_{idx}.npy"
        np.save(os.path.join(SAMPLE_DIR, fname), x[i].astype(np.float32))
        manifest.append({
            "id": f"{cls_name}_{idx}",
            "file": fname,
            "label": int(label),
            "class_name": config.UT_HAR_CLASSES[label],
        })

    with open(os.path.join(SAMPLE_DIR, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"导出 {len(manifest)} 条样本到 {SAMPLE_DIR}")
    for m in manifest:
        print(f"  {m['id']:<20} 真实标签={m['class_name']}")


if __name__ == "__main__":
    main()
