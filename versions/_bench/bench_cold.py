# -*- coding: utf-8 -*-
"""冷启动：在全新进程里测“第一个请求”的墙钟时间与服务端自报 latency_ms。
用法：PYTHONPATH=<代码根> python bench_cold.py
"""
import json
import os
import time

import numpy as np

import web.app as A

arr = np.load(os.path.join(A.SAMPLE_DIR, "fall_0.npy"))
t0 = time.perf_counter()
r = A.predict(arr, "lenet")
wall = (time.perf_counter() - t0) * 1000
t1 = time.perf_counter()
r2 = A.predict(arr, "lenet")
wall2 = (time.perf_counter() - t1) * 1000
print(json.dumps({
    "first_request_wall_ms": round(wall, 2),
    "first_reported_latency_ms": round(r["latency_ms"], 2),
    "second_request_wall_ms": round(wall2, 2),
    "second_reported_latency_ms": round(r2["latency_ms"], 2),
}, ensure_ascii=False))
