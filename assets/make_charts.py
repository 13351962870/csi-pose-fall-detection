# -*- coding: utf-8 -*-
"""生成汇报 PPT 用的图表素材，输出到 assets/ 目录。"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import config  # noqa: E402

ASSETS = os.path.join(ROOT, "assets")
os.makedirs(ASSETS, exist_ok=True)

# 中文字体
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

CLASS_SHORT = ["lie", "fall", "walk", "pickup", "run", "sit", "stand"]
BLUE = "#2563EB"
GREEN = "#16A34A"
RED = "#DC2626"

# ===== 核对自训练日志的真实结果 =====
# LeNet 混淆矩阵（行=真实，列=预测）
CM_LENET = np.array([
    [61, 0, 0, 2, 0, 1, 2],
    [0, 43, 2, 0, 0, 0, 0],
    [0, 0, 144, 0, 1, 2, 0],
    [0, 0, 0, 50, 0, 0, 0],
    [0, 0, 2, 2, 117, 0, 0],
    [1, 0, 1, 0, 0, 37, 1],
    [0, 0, 1, 0, 0, 3, 27],
])
CM_MOBILE = np.array([
    [56, 0, 0, 5, 3, 2, 0],
    [0, 43, 2, 0, 0, 0, 0],
    [0, 0, 144, 0, 3, 0, 0],
    [0, 1, 0, 47, 1, 0, 1],
    [0, 0, 0, 0, 121, 0, 0],
    [5, 2, 0, 2, 0, 25, 6],
    [3, 0, 0, 2, 0, 4, 22],
])

METRICS = {
    "LeNetCNN": {"acc": 95.80, "recall": 95.6, "f1": 97.7, "params": "295,655"},
    "MobileLite": {"acc": 91.60, "recall": 95.6, "f1": 94.5, "params": "8,152"},
}


def chart_model_compare():
    """两模型关键指标对比柱状图。"""
    metrics = ["整体准确率", "跌倒召回率", "跌倒 F1"]
    keys = ["acc", "recall", "f1"]
    labels = list(METRICS.keys())
    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for i, label in enumerate(labels):
        vals = [METRICS[label][k] for k in keys]
        bars = ax.bar(x + (i - 0.5) * width, vals, width, label=label,
                      color=[BLUE, GREEN][i])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}",
                    ha="center", fontsize=9)
    ax.set_ylim(0, 110)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("%")
    ax.set_title("两模型测试集指标对比")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(ASSETS, "model_compare.png"), dpi=150)
    plt.close(fig)


def plot_confusion(cm, title, fname):
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(7))
    ax.set_yticks(range(7))
    ax.set_xticklabels(CLASS_SHORT, rotation=45)
    ax.set_yticklabels(CLASS_SHORT)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title(title)
    thresh = cm.max() / 2
    for i in range(7):
        for j in range(7):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "#1f2937", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(os.path.join(ASSETS, fname), dpi=150)
    plt.close(fig)


def chart_csi_heatmap():
    """读取一条跌倒样本，画 CSI 时序热力图。"""
    sample = os.path.join(ASSETS, "..", "web", "samples", "fall_0.npy")
    data = np.load(sample).astype(np.float32)
    data = (data - data.min()) / (data.max() - data.min() + 1e-8)

    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    im = ax.imshow(data, cmap="turbo", aspect="auto")
    ax.set_xlabel("子载波")
    ax.set_ylabel("时间片")
    ax.set_title("跌倒动作 CSI 信号热力图（250 × 90）")
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(os.path.join(ASSETS, "csi_heatmap.png"), dpi=150)
    plt.close(fig)


def chart_confidence():
    """跌倒样本各类别置信度条形（重新跑模型取真实概率）。"""
    import torch
    from src.models import build_model

    device = torch.device("cpu")
    model = build_model("lenet", config.NUM_CLASSES)
    ckpt = os.path.join(ROOT, "checkpoints", "lenet_uthar.pt")
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()

    data = np.load(os.path.join(ASSETS, "..", "web", "samples", "fall_0.npy")).astype(np.float32)
    data = (data - data.min()) / (data.max() - data.min() + 1e-8)
    x = torch.from_numpy(data).reshape(1, 1, 250, 90)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1).numpy()[0]

    order = np.argsort(probs)[::-1]
    names = [config.UT_HAR_CLASSES[i] for i in order]
    vals = [probs[i] * 100 for i in order]
    colors = [RED if v == max(vals) else BLUE for v in vals]

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    bars = ax.barh(names[::-1], vals[::-1], color=colors[::-1])
    for b, v in zip(bars, vals[::-1]):
        ax.text(v + 1, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=9)
    ax.set_xlim(0, 110)
    ax.set_xlabel("置信度 (%)")
    ax.set_title("跌倒样本各类别预测置信度")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(ASSETS, "confidence.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    chart_model_compare()
    plot_confusion(CM_LENET, "LeNetCNN 混淆矩阵", "cm_lenet.png")
    plot_confusion(CM_MOBILE, "MobileLiteCNN 混淆矩阵", "cm_mobile.png")
    chart_csi_heatmap()
    chart_confidence()
    print("图表已生成到:", ASSETS)
    for f in os.listdir(ASSETS):
        print("  ", f)
