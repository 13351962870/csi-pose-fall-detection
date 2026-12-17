# -*- coding: utf-8 -*-
"""离线回放数据源：把 .npy (250,90) 或整个目录按帧速吐出来。

没有硬件时用它验证"采集 → 攒窗 → 推理 → 告警"整条链路和真机完全一致，
只是帧来自磁盘而不是空口。
"""
import glob
import os
import time

import numpy as np


class ReplaySource:
    name = "replay"

    def __init__(self, path: str, rate_hz: float = 1000.0, loop: bool = True):
        self.path, self.rate, self.loop = path, rate_hz, loop
        if os.path.isdir(path):
            self.files = sorted(glob.glob(os.path.join(path, "*.npy")))
        else:
            self.files = [path]

    def frames(self):
        while True:
            for fp in self.files:
                arr = np.load(fp)
                arr = np.asarray(arr, dtype=np.float32).reshape(250, 90)
                for row in arr:
                    yield row
                    if self.rate > 0:
                        time.sleep(1.0 / self.rate)
            if not self.loop:
                return
