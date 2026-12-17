# -*- coding: utf-8 -*-
"""无线鲁棒性实验：SNR、遮挡增益倾斜、丢包、位置域扰动。

为什么要做：UT-HAR 是"一个房间、一对收发、一次采"的数据，模型在测试集上
94% 并不代表换个房间还能用。这一组实验不新增数据，只用链路层面的扰动
模拟"信号变差 / 被家具挡 / 换位置"，把泛化能力的边界说清楚。

输出：
    bench/robustness_v4.json
    figures/v4_无线鲁棒性.png
"""
import json
import os
import sys
import argparse

import numpy as np
import torch

VERSION_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, VERSION_DIR)

from src import config, dataset  # noqa: E402
from src.dataset import doppler_channel  # noqa: E402
from src.models import build_model  # noqa: E402

CKPT = os.environ.get("CSI_CKPT") or os.path.join(VERSION_DIR, "checkpoints")
OUT_JSON = os.path.join(VERSION_DIR, "bench", "robustness_v4.json")
OUT_PNG = os.path.join(VERSION_DIR, "figures", "v4_无线鲁棒性.png")


def to_inputs(amps: np.ndarray) -> torch.Tensor:
    """(N,250,90) 幅度 → (N,2,250,90)：逐样本 min-max + 多普勒，与网页同一套处理。"""
    a = amps.astype(np.float32)
    mn = a.min(axis=(1, 2), keepdims=True)
    mx = a.max(axis=(1, 2), keepdims=True)
    a = (a - mn) / (mx - mn + 1e-8)
    d = doppler_channel(a)
    return torch.from_numpy(np.stack([a, d], axis=1))


@torch.no_grad()
def acc(model, amps, y):
    preds = []
    for i in range(0, len(amps), 128):
        preds.append(model(to_inputs(amps[i:i + 128])).argmax(1).numpy())
    p = np.concatenate(preds)
    return float((p == y).mean())


def add_awgn(amps, snr_db, rng):
    p_sig = np.mean(amps ** 2)
    p_noise = p_sig / (10 ** (snr_db / 10))
    return np.clip(amps + rng.normal(0, np.sqrt(p_noise), amps.shape), 0, None)


def gain_tilt(amps, depth, rng):
    """遮挡/位置不同：给 90 路子载波加平滑的增益倾斜（不同频点衰减不同）。"""
    base = np.linspace(-1, 1, amps.shape[2])
    out = []
    for a in amps:
        k = rng.uniform(0.5, 1.0)
        g = 1.0 + depth * k * base + depth * 0.3 * rng.normal(size=base.shape)
        out.append(a * g[None, :])
    return np.stack(out)


def packet_loss(amps, ratio, rng):
    """丢包：随机把一部分帧整帧丢掉，用前一帧补（真实网卡丢包就是这样）。"""
    out = amps.copy()
    n, t, _ = amps.shape
    mask = rng.random((n, t)) < ratio
    for i in range(n):
        idx = np.where(mask[i])[0]
        for j in idx:
            out[i, j] = out[i, max(0, j - 1)]
    return out


def location_templates(amps, n_tpl=6, seed=11):
    """位置域扰动：每套模板 = 固定的一组子载波增益 + 慢变多径起伏，模拟换位置。"""
    rng = np.random.default_rng(seed)
    res = []
    for k in range(n_tpl):
        base = np.linspace(-1, 1, amps.shape[2])
        g = 1.0 + 0.35 * rng.uniform(-1, 1) * base + 0.18 * rng.normal(size=base.shape)
        ripple = 0.10 * np.sin(np.linspace(0, rng.uniform(2, 6), amps.shape[1]))[:, None]
        res.append(np.clip(amps * g[None, None, :] * (1 + ripple), 0, None))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="fusion", choices=["fusion", "lenet", "mobilelite"],
                    help="默认评测线上默认的三流融合，能与网页数字对齐")
    args = ap.parse_args()

    _, _, test_loader = dataset.load_ut_har(256, aug=False, channels=2)
    xs, ys = [], []
    for x, y in test_loader:
        xs.append(x[:, 0].numpy())  # 用幅度通道做扰动，再重新算多普勒
        ys.append(y.numpy())
    amps = np.concatenate(xs)
    y = np.concatenate(ys)
    rng = np.random.default_rng(7)

    from web import app as webapp  # 复用网页里的模型装载，保证口径一致

    model = webapp.get_model(args.model)

    base = acc(model, amps, y)
    print(f"基线准确率 {base:.4f}")

    snr = {}
    for db in (30, 20, 15, 10, 5):
        snr[str(db)] = round(acc(model, add_awgn(amps, db, rng), y), 4)
        print(f"SNR {db} dB → {snr[str(db)]:.4f}")

    tilt = {}
    for d in (0.10, 0.20, 0.35):
        tilt[str(d)] = round(acc(model, gain_tilt(amps, d, rng), y), 4)
        print(f"增益倾斜 {d} → {tilt[str(d)]:.4f}")

    loss = {}
    for r in (0.05, 0.10, 0.20):
        loss[str(r)] = round(acc(model, packet_loss(amps, r, rng), y), 4)
        print(f"丢包 {r} → {loss[str(r)]:.4f}")

    locs = [round(acc(model, t, y), 4) for t in location_templates(amps)]
    print("位置模板:", locs)

    out = {
        "model": args.model,
        "base": round(base, 4),
        "snr_db": snr,
        "gain_tilt": tilt,
        "packet_loss": loss,
        "locations": locs,
        "location_mean": round(float(np.mean(locs)), 4),
        "location_std": round(float(np.std(locs)), 4),
        "note": "链路条件仿真：不新增数据，模拟信号衰减/遮挡/丢包/换位置；用于说明泛化边界，不代表真实多房间实测。",
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    # 出一张图（中文字体走 Windows 自带黑体）
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))
    dbs = [int(k) for k in snr]
    axes[0].plot(dbs, [snr[str(d)] for d in dbs], "o-", color="#2563eb")
    axes[0].axhline(base, ls="--", color="#9ca3af", lw=1, label=f"基线 {base:.3f}")
    axes[0].set_title("信号变差（加高斯白噪声）")
    axes[0].set_xlabel("SNR / dB")
    axes[0].set_ylabel("准确率")
    axes[0].invert_xaxis()
    axes[0].legend(fontsize=8)

    axes[1].bar([str(k) for k in tilt], [tilt[k] for k in tilt], color="#60a5fa")
    axes[1].axhline(base, ls="--", color="#9ca3af", lw=1)
    axes[1].set_title("被遮挡 / 换位置（子载波增益倾斜）")
    axes[1].set_ylim(0, 1)
    axes[1].set_xlabel("倾斜深度")

    axes[2].bar([str(k) for k in loss], [loss[k] for k in loss], color="#f59e0b")
    axes[2].axhline(base, ls="--", color="#9ca3af", lw=1)
    axes[2].set_title("丢包（帧丢失率）")
    axes[2].set_ylim(0, 1)
    axes[2].set_xlabel("丢包率")
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.suptitle(f"v4 模型在链路条件扰动下的准确率（{args.model}，测试集 500 条）", fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    fig.savefig(OUT_PNG, dpi=160)
    print("图:", OUT_PNG)


if __name__ == "__main__":
    main()
