# -*- coding: utf-8 -*-
"""v4 安全模块：无线信道指纹、重放/伪造检测、对抗扰动攻击与检测。

为什么放在这个项目里：
    WiFi 感知没有摄像头，靠的是"信道的形状"。可这也意味着——谁能伪造出
    一段像样的 CSI，谁就能让系统"看到"一个不存在的人，或者让一个真跌倒
    被报成"在走路"。这正是无线网络安全的典型问题：物理层数据本身没有
    身份，得靠指纹来背书。

三类能力：
    1. 信道指纹 (channel_fingerprint)：从幅度矩阵提取 19 维特征，描述
       "这一对收发设备、这一个房间"的多径结构。同一链路稳定，换位置/换
       设备就漂移。
    2. 重放 / 伪造检测 (check_window)：重放看"是不是把旧数据又播了一遍"
       （与注册窗口几乎完全重合）；伪造看"指纹离注册分布有多远"。
    3. 对抗扰动 (fgsm / pgd)：在幅度上加肉眼不可见的扰动让模型判错，
       并用高频能量比检测出"这段信号被人动过手脚"。

注意：这里的阈值来自 UT-HAR 同场景测试集，属于原理验证；换成实采多房间
数据后需要用注册阶段的样本重新标定。
"""
import numpy as np
import torch
import torch.nn.functional as F

from . import config

EPS = 1e-8


# ---------------------------------------------------------------- 指纹特征


def channel_fingerprint(amp: np.ndarray) -> np.ndarray:
    """从幅度矩阵 (250, 90) 提取 19 维信道指纹。

    分组：
      - 子载波相关矩阵的前 8 个归一化特征值（多径结构的"形状"）
      - 子载波平均增益轮廓压成 8 段（不同频点的衰减，跟位置强相关）
      - 运动能量、时间标准差、高频噪声比（3 维，跟环境噪声底相关）
    """
    x = np.asarray(amp, dtype=np.float64)
    if x.ndim == 3:
        x = x[0]
    x = x.reshape(250, 90)
    x = x - x.mean(axis=0, keepdims=True)

    # 1) 子载波间相关矩阵特征值谱
    c = np.corrcoef(x.T)
    c = np.nan_to_num(c, nan=0.0)
    eig = np.linalg.eigvalsh(c)[::-1][:8]
    eig = eig / (eig.sum() + EPS)

    # 2) 子载波增益轮廓（8 段）。注意 90 路不能被 8 整除，用 array_split 均分再取均值
    prof = np.abs(x).mean(axis=0)
    prof = np.array([seg.mean() for seg in np.array_split(prof, 8)])
    prof = prof / (prof.mean() + EPS)

    # 3) 动态与噪声特征
    d1 = np.abs(np.diff(x, axis=0)).mean()
    std = x.std()
    d2 = np.abs(np.diff(x, n=2, axis=0)).mean()
    hf = d2 / (d1 + EPS)

    return np.concatenate([eig, prof, [d1, std, hf]]).astype(np.float64)


class LinkRegistry:
    """注册阶段收集"这条链路长什么样"，之后用来判真伪。"""

    def __init__(self, name: str = "default"):
        self.name = name
        self.feats = []        # 注册窗口的指纹
        self.windows = []      # 注册窗口的幅度（用于重放比对）
        self.feat_mean = None
        self.feat_std = None
        self.threshold = None

    # -- 注册 --------------------------------------------------------
    def add(self, amps):
        for a in amps:
            a = np.asarray(a, dtype=np.float64).reshape(250, 90)
            self.feats.append(channel_fingerprint(a))
            # 重放比对用降采样版本，省内存也够用
            self.windows.append(a[::5, ::3].copy())
        self._finalize()
        return len(self.feats)

    def _finalize(self):
        if not self.feats:
            return
        f = np.stack(self.feats)
        self.feat_mean = f.mean(axis=0)
        self.feat_std = f.std(axis=0) + 0.05  # 下限防止某维方差为 0 把距离放大
        # 阈值：注册样本到中心距离的 p95 × 1.2，下限 0.95。
        # 实测（bench/security_eval.json，30 窗口注册）：真样本距离 p95≈0.91、最大 1.35，
        # 伪造注入最小 1.24——取 1.0~1.2 之间能同时做到"真样本 97% 放行、伪造 100% 拦下"。
        # 网页只注册 7 个窗口时 p95 偏小，用 0.95 的下限兜住，避免正常窗口被误判。
        d = self._mahal(f)
        self.threshold = float(max(0.95, np.percentile(d, 95) * 1.2))

    def _mahal(self, feats):
        z = (feats - self.feat_mean) / self.feat_std
        return np.sqrt((z ** 2).sum(axis=1) / len(self.feat_mean))

    # -- 判定 --------------------------------------------------------
    def check(self, amp: np.ndarray) -> dict:
        if self.feat_mean is None:
            return {"verdict": "unregistered", "reason": "尚未注册链路指纹", "distance": None}
        a = np.asarray(amp, dtype=np.float64).reshape(250, 90)
        f = channel_fingerprint(a)
        d = float(self._mahal(f[None, :])[0])

        # 重放：与任一注册窗口逐点几乎一致
        small = a[::5, ::3]
        replay_dist = min(float(np.abs(small - w).mean()) for w in self.windows) if self.windows else 9.9
        d1 = f[-3]                                                   # 时间维粗糙度
        ref_d1 = float(np.median([x[-3] for x in self.feats])) if self.feats else d1

        if replay_dist < 0.004:
            verdict, reason = "replay", f"与已登记窗口几乎完全重合（平均差 {replay_dist:.4f}），判为重放"
        elif d1 > ref_d1 * 1.6:
            verdict, reason = ("forged",
                               f"时间维粗糙度 {float(d1):.4f} 是参考值 {ref_d1:.4f} 的 {float(d1) / (ref_d1 + EPS):.1f} 倍，"
                               "信号被人为叠加/篡改（真实 CSI 幅度是平滑的）")
        elif d > self.threshold:
            verdict, reason = "forged", f"指纹偏离注册分布（马氏距离 {d:.2f} > 阈值 {self.threshold:.2f}），疑似伪造注入"
        else:
            verdict, reason = "genuine", f"指纹与注册链路一致（距离 {d:.2f} ≤ {self.threshold:.2f}）"

        return {
            "verdict": verdict,
            "reason": reason,
            "distance": round(d, 3),
            "threshold": round(self.threshold, 3),
            "replay_diff": round(replay_dist, 5),
            "roughness": round(float(d1), 5),
            "roughness_reference": round(ref_d1, 5),
            "tamper_hint": bool(d1 > ref_d1 * 1.6),
            "fingerprint": [round(float(v), 4) for v in f],
        }


# ---------------------------------------------------------------- 对抗扰动


def _to_tensor(amp: np.ndarray) -> torch.Tensor:
    """(250,90) → (1, 2, 250, 90)：通道 1 由函数内部按同一条流水线重建。"""
    from .dataset import doppler_channel

    a = np.asarray(amp, dtype=np.float32).reshape(1, 250, 90)
    d = doppler_channel(a)
    return torch.from_numpy(np.concatenate([a[:, None], d[:, None]], axis=1))


def _rebuild(x_adv: torch.Tensor, base: np.ndarray) -> torch.Tensor:
    """把扰动后的幅度通道重新过一遍多普勒计算，保证两条通道自洽（更强攻击）。"""
    from .dataset import doppler_channel

    a = x_adv[:, 0].detach().numpy()
    d = doppler_channel(a)
    return torch.from_numpy(np.concatenate([a[:, None], d[:, None]], axis=1))


def _predict_probs(model, x):
    with torch.no_grad():
        return torch.softmax(model(x), dim=1)


def fgsm(model, amp: np.ndarray, eps: float = 0.02, target: int = None):
    """单步 FGSM。target=None 时为"最不相似方向"攻击，否则朝指定类别推。"""
    x = _to_tensor(amp)
    x.requires_grad_(True)
    logits = model(x)
    if target is None:
        loss = -F.cross_entropy(logits, logits.argmax(1))
    else:
        loss = F.cross_entropy(logits, torch.tensor([target]))
    model.zero_grad(set_to_none=True)
    loss.backward()
    g = x.grad.detach()
    x_adv = (x + eps * g.sign()).clamp(0, 1).detach()
    return _rebuild(x_adv, amp)


def pgd(model, amp: np.ndarray, eps: float = 0.02, steps: int = 8, alpha: float = None, target: int = None):
    """多步 PGD，扰动限制在 L∞ 球 eps 内。"""
    alpha = alpha or eps / 4
    x0 = _to_tensor(amp)
    x = x0.clone().detach()
    for _ in range(steps):
        x.requires_grad_(True)
        logits = model(x)
        if target is None:
            loss = -F.cross_entropy(logits, logits.argmax(1))
        else:
            loss = F.cross_entropy(logits, torch.tensor([target]))
        model.zero_grad(set_to_none=True)
        loss.backward()
        x = x.detach() + alpha * x.grad.sign()
        delta = (x - x0).clamp(-eps, eps)
        x = (x0 + delta).clamp(0, 1).detach()
    return x


def attack_once(model, amp: np.ndarray, eps: float = 0.02, steps: int = 8, target: int = None):
    """跑一次攻击，返回干净/对抗两侧的预测与扰动幅度。"""
    model.eval()
    x0 = _to_tensor(amp)
    p0 = _predict_probs(model, x0)[0]
    if steps <= 1:
        xa = fgsm(model, amp, eps, target)
    else:
        xa = pgd(model, amp, eps, steps, target=target)
    pa = _predict_probs(model, xa)[0]
    linf = float((xa - x0).abs().max())
    return {
        "clean_pred": config.UT_HAR_CLASSES[int(p0.argmax())],
        "clean_conf": float(p0.max()),
        "adv_pred": config.UT_HAR_CLASSES[int(pa.argmax())],
        "adv_conf": float(pa.max()),
        "success": bool(int(p0.argmax()) != int(pa.argmax())),
        "linf": round(linf, 4),
        "clean_probs": [round(float(v), 4) for v in p0],
        "adv_probs": [round(float(v), 4) for v in pa],
        "adv_amp": xa[0, 0].numpy().round(4).tolist(),
    }


def smooth_defense(amp: np.ndarray, k: int = 3) -> np.ndarray:
    """防御一：沿时间做 k 帧滑动平均，抹掉高频对抗扰动。"""
    x = np.asarray(amp, dtype=np.float32).reshape(250, 90)
    kernel = np.ones(k, dtype=np.float32) / k
    pad = np.pad(x, ((k // 2, k // 2), (0, 0)), mode="edge")
    out = np.stack([np.convolve(pad[:, j], kernel, mode="valid") for j in range(x.shape[1])], axis=1)
    return out.astype(np.float32)


def tamper_score(amp: np.ndarray, ref: float, k: float = 1.6) -> dict:
    """防御二：时间维"粗糙度"检测。

    为什么不用 d2/d1 的比值：人对 CSI 逐点加 ±ε 的扰动，会让一阶差分 d1 和二阶差分
    d2 一起变大，比值几乎不变，检测不出来（v4 第一版就是这么写的，测出来 0%）。
    改成盯住 d1 的**绝对增量**：真实 CSI 幅度是平滑的，人为叠加的抖动一定会抬高 d1。
    ref 传入注册阶段算出的 d1 参考值（channel_fingerprint 的第 17 维）。
    """
    x = np.asarray(amp, dtype=np.float64).reshape(250, 90)
    d1 = float(np.abs(np.diff(x, axis=0)).mean())
    d2 = float(np.abs(np.diff(x, n=2, axis=0)).mean())
    return {
        "roughness": round(d1, 5),
        "reference": round(float(ref), 5),
        "ratio": round(d1 / (float(ref) + EPS), 3),
        "hf_ratio": round(d2 / (d1 + EPS), 3),
        "suspicious": bool(d1 > float(ref) * k),
    }
