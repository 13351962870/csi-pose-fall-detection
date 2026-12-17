# -*- coding: utf-8 -*-
"""v4 实体设备接入层。

统一的"数据源"约定：一个数据源就是一串 90 维幅度帧（每帧对应一个数据包）。
上层只认帧，不关心它是从 UDP、路由器 HTTP 还是离线文件来的——

    SourceAdapter.frames()  ->  逐帧 yield np.ndarray(90,)

三种已实现的适配器：
    UDPSource     真实网卡（Intel 5300 / Atheros CSI Tool）发出的 UDP 包
    HTTPPullSource 支持 HTTP 吐 CSI 的路由器/网关（OpenWRT 插件、ESP32 网关）
    ReplaySource  离线 .npy，用来在没有硬件时跑通同一条链路

采集端把帧攒成 250 帧窗口后 POST 到 /api/ingest，网页端就当"实时数据"处理。
"""
from .udp_source import UDPSource
from .http_pull import HTTPPullSource
from .replay import ReplaySource

__all__ = ["UDPSource", "HTTPPullSource", "ReplaySource", "build_source"]


def build_source(mode: str, **kwargs):
    mode = (mode or "").lower()
    if mode == "udp":
        return UDPSource(**kwargs)
    if mode == "http":
        return HTTPPullSource(**kwargs)
    if mode == "replay":
        return ReplaySource(**kwargs)
    raise ValueError(f"未知数据源: {mode}，可选 udp / http / replay")
