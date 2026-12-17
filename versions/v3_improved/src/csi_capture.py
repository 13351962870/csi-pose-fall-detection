# -*- coding: utf-8 -*-
"""v3 新增：真实 CSI 采集与相位处理（感知层）。

v1/v2 的感知层是空白的——网页上的"连续流"其实是用多条 UT-HAR 样本
np.concatenate 拼出来的模拟流，全链路只吃幅度、没有任何采集代码。本模块补上
"网卡 → 复数 CSI → (250, 90) 帧"这一段，并提供相位净化，供后续双通道输入使用。

依赖硬件：Intel 5300 / Atheros 网卡 + CSI Tool（Linux），本机 Windows 下无法运行，
因此默认只作为接口与算法实现存在；无硬件时 app.py 会自动回退到样本模式。

核心流程：
    open_socket()  → 收 UDP 包（CSI Tool 默认 5500 端口）
    parse_packet() → 解出 (30, Ntx, Nrx) 复数矩阵
    sanitize_phase() → 去卷绕 + 线性拟合去斜率 + 相邻天线取差
    CSIFrameBuffer.push() → 按时间累积到 250 帧，输出 (1, 250, 90)
"""
import socket
import struct
import time

import numpy as np

from . import config

TARGET_SUBCARRIERS = 90
WINDOW = 250


def open_socket(port: int = 5500, host: str = "0.0.0.0", timeout: float = 1.0):
    """建立 UDP 监听，返回已绑定端口的 socket。调用方负责 close()。"""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.settimeout(timeout)
    sock.bind((host, port))
    return sock


def parse_packet(buf: bytes):
    """把一帧 UDP 负载解成复数 CSI 矩阵 (30 子载波, ntx, nrx)。

    CSI Tool 的负载格式：timestamp(2B) + 头信息 + 每对天线的 30×(imag, real) int8。
    这里只做最小可用解析，天线数与包头偏移在不同网卡上不同，实际部署需按抓包校准。
    """
    raw = np.frombuffer(buf, dtype=np.int8)
    pairs = raw[2:]
    usable = (pairs.size // 60) * 60
    if usable == 0:
        raise ValueError("CSI 负载长度不足，无法解析出一帧")
    iq = pairs[:usable].astype(np.float32).reshape(-1, 30, 2)
    csi = iq[..., 1] + 1j * iq[..., 0]        # real + j*imag
    return np.transpose(csi, (1, 0, 2))       # (30, ntx, nrx)


def sanitize_phase(csi: np.ndarray):
    """相位净化，返回 (幅值, 净化后相位差)。

    1) np.unwrap 沿子载波去卷绕（原始相位被限制在 [-pi, pi]，会跳变）；
    2) 对每个天线对做线性拟合，减掉随子载波序号变化的斜率
       —— 这段斜率来自采样时钟/载波频偏，是纯干扰（SpotFi 的做法）；
    3) 取相邻天线对的相位差，把发射端和接收端的公共相位偏移一并消掉。
    """
    amp = np.abs(csi)
    phase = np.unwrap(np.angle(csi), axis=0)
    idx = np.arange(phase.shape[0], dtype=np.float32)
    for t in range(phase.shape[1]):
        for r in range(phase.shape[2]):
            y = phase[:, t, r]
            a, b = np.polyfit(idx, y, 1)
            phase[:, t, r] = y - (a * idx + b)
    if phase.shape[2] >= 2:
        phase = np.diff(phase, axis=2)[..., 0]
    else:
        phase = phase[..., 0]
    return amp, phase


def to_channel(amp: np.ndarray, phase: np.ndarray):
    """把任意子载波数重采样到 90 路，并堆成模型输入通道。

    返回 (C, 90)：默认 C=1 只用幅度（UT-HAR 只有幅度）；实采到时 C=2。
    """
    def resample(x):
        src = np.arange(x.shape[0])
        dst = np.linspace(0, x.shape[0] - 1, TARGET_SUBCARRIERS)
        if x.ndim == 1:
            return np.interp(dst, src, x)
        return np.stack([np.interp(dst, src, x[:, i]) for i in range(x.shape[1])], axis=1)

    a = resample(amp.mean(axis=(1, 2)) if amp.ndim == 3 else amp)
    if config.INPUT_SHAPE[0] == 1:
        return a[None, :].astype(np.float32)
    p = resample(phase.mean(axis=1) if phase.ndim == 2 else phase)
    return np.stack([a, p]).astype(np.float32)


class CSIFrameBuffer:
    """把持续到达的帧攒成 250 帧一个窗口，供模型直接推理。"""

    def __init__(self, window: int = WINDOW, stride: int = 25):
        self.window, self.stride = window, stride
        self.buf = np.zeros((0, config.INPUT_SHAPE[1], TARGET_SUBCARRIERS), dtype=np.float32)
        self._since = 0

    def push(self, frame: np.ndarray):
        """frame: (C, 90) 或 (90,)。返回可直接送模型的 (1, C, 250, 90) 或 None。"""
        f = frame if frame.ndim == 2 else frame[None, :]
        self.buf = np.concatenate([self.buf[-self.window + 1:], f], axis=0)
        self._since += 1
        if len(self.buf) < self.window or self._since < self.stride:
            return None
        self._since = 0
        win = self.buf[-self.window:]                       # (250, C, 90)
        return np.transpose(win, (1, 0, 2))[None]           # (1, C, 250, 90)

    def drain(self, sock, max_frames: int = 500):
        """从 socket 连收若干帧，返回攒出的窗口列表（无硬件时会因超时直接返回空）。"""
        out = []
        for _ in range(max_frames):
            try:
                buf, _ = sock.recvfrom(4096)
            except socket.timeout:
                break
            amp, phase = sanitize_phase(parse_packet(buf))
            win = self.push(to_channel(amp, phase))
            if win is not None:
                out.append(win)
        return out


def live_available(port: int = 5500) -> bool:
    """探测本机是否真的有 CSI 数据源在发包（用于 app.py 的 sample/live 双模式）。"""
    try:
        sock = open_socket(port=port, timeout=0.3)
    except OSError:
        return False
    try:
        sock.recvfrom(4096)
        return True
    except socket.timeout:
        return False
    finally:
        sock.close()


if __name__ == "__main__":
    print("探测 5500 端口 1 秒……", end=" ")
    print("有 CSI 源" if live_available() else "无 CSI 源（回退样本模式）")
    t0 = time.time()
    print(f"INPUT_SHAPE={config.INPUT_SHAPE} | 相位净化单帧耗时约 "
          f"{(time.time() - t0) * 1000:.2f} ms（占位测量）")
