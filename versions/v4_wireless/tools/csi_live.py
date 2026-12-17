# -*- coding: utf-8 -*-
"""把数据源接进网页：逐帧收 → 攒 250 帧 → POST /api/ingest。

用法：
    # 有真机（Linux + CSI Tool，UDP 5500）
    python tools/csi_live.py --mode udp --port 5500

    # 路由器/网关吐 HTTP
    python tools/csi_live.py --mode http --src http://192.168.1.10/csi

    # 没硬件，用离线样本验证链路
    python tools/csi_live.py --mode replay --file ../web/samples/fall_1.npy --rate 400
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
from src.sources import build_source  # noqa: E402


def post_window(url: str, api_key: str, window: np.ndarray, source_name: str):
    payload = {
        "source": source_name,
        "frames": np.asarray(window, dtype=np.float32).round(5).tolist(),
        "device": source_name,
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/api/ingest",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-API-Key": api_key},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    ap = argparse.ArgumentParser(description="CSI 采集端：把帧推进网页")
    ap.add_argument("--mode", default="replay", choices=["udp", "http", "replay"])
    ap.add_argument("--url", default="http://127.0.0.1:5000")
    ap.add_argument("--key", default=config.INGEST_API_KEY)
    ap.add_argument("--port", type=int, default=5500)
    ap.add_argument("--src", default="http://127.0.0.1:8088/csi")
    ap.add_argument("--file", default=os.path.join(VERSION_DIR, "web", "samples", "fall_1.npy"))
    ap.add_argument("--rate", type=float, default=1000.0, help="回放帧率（真机可设 0 不限速）")
    ap.add_argument("--window", type=int, default=250)
    args = ap.parse_args()

    kwargs = {"udp": {"port": args.port},
              "http": {"url": args.src},
              "replay": {"path": args.file, "rate_hz": args.rate}}[args.mode]
    source = build_source(args.mode, **kwargs)
    print(f"[采集端] 模式={args.mode} 目标={args.url} 窗口={args.window} 帧")

    buf = []
    t0 = time.time()
    for frame in source.frames():
        if frame is None:
            continue
        buf.append(frame)
        if len(buf) < args.window:
            continue
        win = np.stack(buf[-args.window:])
        try:
            r = post_window(args.url, args.key, win, source.name)
            if r.get("window_ready"):
                p = r.get("prediction") or {}
                print(f"[推窗] → {p.get('predicted_cn', '—')} "
                      f"{p.get('confidence', 0):.3f} | 累计 {int(time.time() - t0)}s")
            else:
                print(f"[推窗] 已收 {r.get('frames', len(buf))} 帧，等待攒满")
        except Exception as e:  # noqa: BLE001
            print(f"[推窗失败] {e}")
        time.sleep(0.02)


if __name__ == "__main__":
    main()
