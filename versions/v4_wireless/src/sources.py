# -*- coding: utf-8 -*-
"""采集端数据源：把"哪里来的 CSI"统一成同一个逐帧迭代器。

tools/csi_live.py 只做三件事——收帧、攒 250 帧、POST /api/ingest，
具体从哪收由这里的三个源决定：

    ReplaySource  离线 .npy 样本回放（无硬件时验证整条链路）
    UdpSource     Intel 5300 / Atheros + Linux CSI Tool，UDP 5500 端口收包
    HttpSource    路由器/网关把 CSI 吐成 JSON，HTTP 轮询拉

三者的约定完全一样：name 是数据源名字（会显示在网页"数据源"上），
frames() 是一个不停产出 (90,) 幅度帧的生成器。
"""
import time

import numpy as np

from . import csi_capture

TARGET = csi_capture.TARGET_SUBCARRIERS      # 90
WINDOW = csi_capture.WINDOW                  # 250


def _to_frames(arr: np.ndarray):
    """把 (250, 90) / (1, 250, 90) / (250, C, 90) 统一拆成逐帧 (90,)。"""
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 3 and a.shape[0] in (1, 2) and a.shape[1] == WINDOW:
        a = a[0] if a.shape[0] == 1 else a.mean(axis=0)
    elif a.ndim == 3:
        a = a.mean(axis=1)
    if a.ndim != 2:
        raise ValueError(f"样本形状应形如 (250, 90)，实际 {a.shape}")
    if a.shape[1] != TARGET:
        # 子载波数不一致（如 ESP32 的 64 路）时按列线性插值到 90 路
        src = np.arange(a.shape[1])
        dst = np.linspace(0, a.shape[1] - 1, TARGET)
        a = np.stack([np.interp(dst, src, a[:, i]) for i in range(a.shape[1])], axis=1)
    return a.astype(np.float32)


class ReplaySource:
    """离线样本回放：把一条 (250, 90) 的 npy 当连续流循环吐出来。"""

    def __init__(self, path: str, rate_hz: float = 400.0, loop: bool = True):
        self.path = path
        self.rate = max(1.0, float(rate_hz or 400.0))
        self.loop = loop
        self.name = "replay"

    def frames(self):
        data = _to_frames(np.load(self.path))
        dt = 1.0 / self.rate
        while True:
            for i in range(len(data)):
                yield data[i]
                time.sleep(dt)
            if not self.loop:
                return


class UdpSource:
    """真机：Linux CSI Tool 把每包 CSI 发到 UDP 端口，这里解包成幅度帧。

    每帧走 parse_packet → sanitize_phase → to_channel，输出 90 路幅度。
    不同网卡的包头偏移不一样，parse_packet 里留了最小可用解析，实机若错位
    需要按抓包调整（见 src/csi_capture.py:38 的说明）。
    """

    def __init__(self, port: int = 5500, rate_hz: float = 0.0, name: str = "udp", **_):
        self.port = port
        self.name = name
        self.sock = csi_capture.open_socket(port=port, timeout=2.0)

    def frames(self):
        while True:
            try:
                buf, _ = self.sock.recvfrom(8192)
            except Exception:            # 超时/网卡掉线都当"暂无数据"，不退出
                yield None
                continue
            try:
                amp, phase = csi_capture.sanitize_phase(csi_capture.parse_packet(buf))
                ch = csi_capture.to_channel(amp, phase)
            except Exception:
                continue
            yield np.asarray(ch, dtype=np.float32).reshape(-1)[:TARGET]


class HttpSource:
    """网关模式：路由器/ESP32 上位机把 CSI 放在 HTTP 接口上，这里定时拉。

    期望返回 {"amp": [[90 个数], ...]} 或 {"frames": [...]}；
    只给单帧 {"amp": [90 个数]} 也可以。
    """

    def __init__(self, url: str, rate_hz: float = 20.0, name: str = "http", **_):
        import json
        import urllib.request

        self.url = url
        self.rate = max(0.5, float(rate_hz or 20.0))
        self.name = name
        self._json = json
        self._urlopen = urllib.request.urlopen

    def frames(self):
        dt = 1.0 / self.rate
        while True:
            try:
                with self._urlopen(self.url, timeout=3) as resp:
                    data = self._json.loads(resp.read().decode("utf-8"))
                rows = data.get("amp") or data.get("frames") or []
                if rows and not isinstance(rows[0], (list, tuple)):
                    rows = [rows]
                for row in rows:
                    yield np.asarray(row, dtype=np.float32)[:TARGET]
            except Exception:
                yield None
            time.sleep(dt)


def build_source(mode: str, **kwargs):
    """给 tools/csi_live.py 用：按模式拿到一个带 name / frames() 的数据源。"""
    mode = (mode or "").lower()
    kwargs.setdefault("rate_hz", kwargs.get("rate") or kwargs.get("rate_hz") or 0)
    if mode == "replay":
        return ReplaySource(kwargs.get("path"), rate_hz=kwargs.get("rate_hz") or 400.0,
                            loop=kwargs.get("loop", True))
    if mode == "udp":
        return UdpSource(port=kwargs.get("port", 5500),
                         name=kwargs.get("name") or "udp")
    if mode == "http":
        return HttpSource(kwargs.get("url"), rate_hz=kwargs.get("rate_hz") or 20.0,
                          name=kwargs.get("name") or "http")
    raise ValueError(f"未知的数据源模式：{mode}（可选 replay / udp / http）")
