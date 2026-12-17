# -*- coding: utf-8 -*-
"""HTTP 拉取数据源：从"会吐 CSI 的设备/网关"取帧。

约定（换设备只改这里的解析，不动上层）：
    GET http://<router>/csi
    ->  {"amp": [0.12, 0.15, ... 90 个数], "ts": 1710000000.123}

很多 OpenWRT CSI 插件、ESP32 CSI 网关、树莓派 nexmon 脚本都能改成吐这个格式；
拿不到 CSI 的路由器（比如只开放管理页的商用 AP）就接不了，这一点在报告里写明。
"""
import json
import time
import urllib.request

import numpy as np


class HTTPPullSource:
    name = "http"

    def __init__(self, url: str, interval: float = 0.001, timeout: float = 1.0, field: str = "amp"):
        self.url, self.interval, self.timeout, self.field = url, interval, timeout, field

    def frames(self):
        while True:
            try:
                with urllib.request.urlopen(self.url, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                row = data.get(self.field) or data.get("csi") or []
                row = np.asarray(row, dtype=np.float32).reshape(-1)
                if row.size >= 90:
                    yield row[:90]
                else:
                    yield None
            except Exception:  # noqa: BLE001
                yield None
            time.sleep(self.interval)
