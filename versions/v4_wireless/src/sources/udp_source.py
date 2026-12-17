# -*- coding: utf-8 -*-
"""UDP 数据源：接收 CSI Tool 发来的数据包，逐帧产出 90 维幅度。

真实部署时：
    1. 在装了 Linux 802.11n CSI Tool 的机器上，把 UDP 目标指到本机；
    2. 本机（或同一网段）跑 tools/csi_live.py --mode udp --port 5500；
    3. 帧被攒成 250 帧窗口后 POST 到网页 /api/ingest。
"""
import socket

import numpy as np

from .. import config
from ..csi_capture import parse_packet, sanitize_phase, to_channel


class UDPSource:
    name = "udp"

    def __init__(self, port: int = 5500, host: str = "0.0.0.0", timeout: float = 1.0):
        self.port, self.host, self.timeout = port, host, timeout

    def frames(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.settimeout(self.timeout)
        sock.bind((self.host, self.port))
        try:
            while True:
                try:
                    buf, addr = sock.recvfrom(8192)
                except socket.timeout:
                    yield None  # 用 None 表示"这一秒没数据"，上层心跳用
                    continue
                try:
                    amp, phase = sanitize_phase(parse_packet(buf))
                except ValueError:
                    continue
                ch = to_channel(amp, phase)          # (C, 90)
                yield ch[0].astype(np.float32)
        finally:
            sock.close()
