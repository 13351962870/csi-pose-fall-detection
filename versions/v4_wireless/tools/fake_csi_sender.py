# -*- coding: utf-8 -*-
"""模拟一台"会吐 CSI 的设备"，直接往网页 /api/ingest 推窗口。

用途：没有路由器/网卡时，证明"设备接入 → 攒窗 → 推理 → 告警"这条路真的通。
真实设备只要按同样格式 POST（或走 tools/csi_live.py 的 UDP/HTTP 适配器）即可。

用法：
    python tools/fake_csi_sender.py --sample fall_1 --times 3
    python tools/fake_csi_sender.py --sample walk_0 --times 2 --url http://127.0.0.1:5000
"""
import argparse
import json
import os
import sys
import time
import urllib.request

import numpy as np

VERSION_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, VERSION_DIR)

from src import config  # noqa: E402


def send(url, key, frames, source="fake-device"):
    payload = {"source": source, "device": "sim-router", "frames": frames}
    req = urllib.request.Request(
        url.rstrip("/") + "/api/ingest",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-API-Key": key},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="fall_1")
    ap.add_argument("--times", type=int, default=3)
    ap.add_argument("--url", default="http://127.0.0.1:5000")
    ap.add_argument("--key", default=config.INGEST_API_KEY)
    ap.add_argument("--delay", type=float, default=0.6)
    args = ap.parse_args()

    path = os.path.join(VERSION_DIR, "web", "samples", f"{args.sample}.npy")
    arr = np.load(path).astype(np.float32).reshape(250, 90)
    frames = arr.round(5).tolist()
    print(f"[模拟设备] 推 {args.sample} × {args.times}，目标 {args.url}")
    for i in range(args.times):
        r = send(args.url, args.key, frames)
        p = r.get("prediction") or {}
        sec = r.get("security") or {}
        print(f"  第 {i+1} 次 → 窗口就绪={r.get('window_ready')} "
              f"判定={p.get('predicted_cn', '被拦截')} {p.get('confidence', '')} "
              f"指纹={sec.get('verdict', '未注册')}")
        time.sleep(args.delay)


if __name__ == "__main__":
    main()
