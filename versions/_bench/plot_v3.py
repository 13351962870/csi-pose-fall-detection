# -*- coding: utf-8 -*-
"""把 v2 → v3 的四项改动效果画成图（供汇报直接用）。"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.environ["CSI_ROOT"]
BENCH = os.path.join(ROOT, "versions", "_bench")
FIG = os.path.join(ROOT, "versions", "v3_improved", "figures")
os.makedirs(FIG, exist_ok=True)

DIAG = json.load(open(os.path.join(BENCH, "diag.json"), encoding="utf-8"))
EVAL = json.load(open(os.path.join(BENCH, "v3_eval_final.json"), encoding="utf-8"))
GATE = json.load(open(os.path.join(BENCH, "gate.json"), encoding="utf-8"))

CN = {"lie": "躺下", "fall": "跌倒", "walk": "走路", "pickup": "捡起",
      "run": "跑步", "sit": "坐下", "stand": "站起"}
KEYS = list(CN.keys())
C_V2, C_V3 = "#9aa5b1", "#e8543f"

# ---------------- 图 1：2×2 总览
fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=160)
fig.suptitle("CSI 跌倒检测  v2 → v3 改进效果（UT-HAR 测试集 500 条）", fontsize=16, y=0.97)

# (a) MobileLite 每类召回
ax = axes[0][0]
v2 = [DIAG["mobilelite"]["per_class"][k]["recall"] * 100 for k in KEYS]
v3 = [EVAL["mobilelite"]["per_class"][k]["recall"] * 100 for k in KEYS]
x = np.arange(len(KEYS))
ax.bar(x - 0.2, v2, 0.4, label="v2 基线", color=C_V2)
ax.bar(x + 0.2, v3, 0.4, label="v3 改进", color=C_V3)
for i, (a, b) in enumerate(zip(v2, v3)):
    ax.text(i + 0.2, b + 1, f"{b:.0f}", ha="center", fontsize=9, color=C_V3)
    ax.text(i - 0.2, a + 1, f"{a:.0f}", ha="center", fontsize=9, color="#5b6672")
ax.set_xticks(x)
ax.set_xticklabels([CN[k] for k in KEYS])
ax.set_ylabel("单类召回率 (%)")
ax.set_ylim(0, 112)
ax.set_title("① 类别加权 + 时间维池化：MobileLite 每类召回", fontsize=12)
ax.legend(loc="lower right", fontsize=9)
ax.grid(axis="y", alpha=0.25)

# (b) 平移鲁棒性
ax = axes[0][1]
sh = [-50, -25, 0, 25, 50]
v2s = [DIAG["mobilelite"]["shift"]["-50"]["acc"] * 100,
       DIAG["mobilelite"]["shift"]["-25"]["acc"] * 100,
       DIAG["mobilelite"]["base_acc"] * 100,
       DIAG["mobilelite"]["shift"]["25"]["acc"] * 100,
       DIAG["mobilelite"]["shift"]["50"]["acc"] * 100]
v3s = [EVAL["mobilelite"]["shift"]["-50"]["acc"] * 100,
       EVAL["mobilelite"]["shift"]["-25"]["acc"] * 100,
       EVAL["mobilelite"]["acc"] * 100,
       EVAL["mobilelite"]["shift"]["25"]["acc"] * 100,
       EVAL["mobilelite"]["shift"]["50"]["acc"] * 100]
ax.plot(sh, v2s, "o-", label="v2 基线", color=C_V2, lw=2)
ax.plot(sh, v3s, "o-", label="v3 改进", color=C_V3, lw=2)
ax.annotate(f"最差点 {min(v3s):.1f}%\n(v2 {min(v2s):.1f}%，+{min(v3s)-min(v2s):.1f}pt)",
            xy=(sh[int(np.argmin(v3s))], min(v3s)), textcoords="offset points",
            xytext=(28, -26), fontsize=9.5, color=C_V3,
            arrowprops=dict(arrowstyle="->", color=C_V3, lw=1.2))
ax.set_xticks(sh)
ax.set_xlabel("窗口整体平移（帧，负=向后）")
ax.set_ylabel("准确率 (%)")
ax.set_ylim(86, 97)
ax.set_title("② 随机平移/伸缩增强：窗口错位下的鲁棒性", fontsize=12)
ax.legend(fontsize=9, loc="lower right")
ax.grid(alpha=0.25)

# (c) 整体精度与跌倒召回
ax = axes[1][0]
labels = ["LeNet 整体", "LeNet 跌倒", "Mobile 整体", "Mobile 跌倒"]
vals2 = [DIAG["lenet"]["base_acc"] * 100, DIAG["lenet"]["per_class"]["fall"]["recall"] * 100,
         DIAG["mobilelite"]["base_acc"] * 100, DIAG["mobilelite"]["per_class"]["fall"]["recall"] * 100]
vals3 = [EVAL["lenet"]["acc"] * 100, EVAL["lenet"]["per_class"]["fall"]["recall"] * 100,
         EVAL["mobilelite"]["acc"] * 100, EVAL["mobilelite"]["per_class"]["fall"]["recall"] * 100]
x = np.arange(len(labels))
ax.bar(x - 0.2, vals2, 0.4, label="v2 基线", color=C_V2)
ax.bar(x + 0.2, vals3, 0.4, label="v3 改进", color=C_V3)
for i, (a, b) in enumerate(zip(vals2, vals3)):
    ax.text(i + 0.2, b + 0.3, f"{b:.1f}\n({b-a:+.1f})", ha="center", fontsize=8.5, color=C_V3)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=9)
ax.set_ylim(85, 101)
ax.set_ylabel("百分比 (%)")
ax.set_title("③ 两套模型的核心指标（括号内为提升量）", fontsize=12)
ax.legend(loc="lower right", fontsize=9)
ax.grid(axis="y", alpha=0.25)

# (d) 付出与代价：参数量 / 体积
ax = axes[1][1]
p2 = [DIAG and 295655, 8152]
p3 = [EVAL["lenet"]["params"], EVAL["mobilelite"]["params"]]
x = np.arange(2)
ax.bar(x - 0.2, p2, 0.4, label="v2", color=C_V2)
ax.bar(x + 0.2, p3, 0.4, label="v3", color=C_V3)
ax.set_yscale("log")
for i, (a, b, s3) in enumerate(zip(p2, p3, [EVAL["lenet"]["size_kb"], EVAL["mobilelite"]["size_kb"]])):
    ax.text(i - 0.2, a * 1.15, f"{a:,}", ha="center", fontsize=8.5, color="#5b6672")
    ax.text(i + 0.2, b * 1.15, f"{b:,}\n({s3:.0f}KB)", ha="center", fontsize=8.5, color=C_V3)
ax.set_xticks(x)
ax.set_xticklabels(["LeNet", "MobileLite"])
ax.set_ylabel("参数量（对数轴）")
ax.set_ylim(3e3, 1.2e6)
ax.set_title("④ 代价：MobileLite 参数 +50%，仍只有 LeNet 的 1/24", fontsize=12)
ax.legend(fontsize=9, loc="upper left")
ax.grid(axis="y", alpha=0.25)

fig.tight_layout(rect=(0, 0, 1, 0.95))
p1 = os.path.join(FIG, "v3_改进效果总览.png")
fig.savefig(p1, bbox_inches="tight")
print("saved", p1)

# ---------------- 图 2：静止门控（实测结论：本数据上不可用）
g = GATE["classes"]
fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=160)
fig2.suptitle("④ 连续监测“跌倒后静止”门控：实测在本数据集上不成立", fontsize=15, color="#b3261e")

ks = KEYS
means = [g[k]["mean"] for k in ks]
colors = [C_V3 if k == "fall" else C_V2 for k in ks]
bars = ax1.bar([CN[k] for k in ks], means, color=colors)
for b, k in zip(bars, ks):
    ax1.text(b.get_x() + b.get_width() / 2, b.get_height() - 0.13,
             f'{g[k]["mean"]:.2f}', ha="center", fontsize=9, color="white", weight="bold")
ax1.axhline(GATE["threshold"], ls="--", color="#1f6feb", lw=1.6)
ax1.text(6.3, GATE["threshold"] + 0.04, "设计阈值 0.40", color="#1f6feb", fontsize=9, ha="right")
ax1.axhspan(0.97, 1.02, color="#b3261e", alpha=0.08)
ax1.text(0.05, 1.14, "七类全部落在 0.98~1.01，与阈值相差 0.6 → 无区分力",
         color="#b3261e", fontsize=9.5)
ax1.set_ylim(0, 1.3)
ax1.set_ylabel("动作后能量 / 动作期能量")
ax1.set_title("各类动作的平均能量比（本应“跌倒最低”）", fontsize=11)
ax1.grid(axis="y", alpha=0.25)

share = [g[k]["below_0.4"] * 100 for k in ks]
bars = ax2.bar([CN[k] for k in ks], share, color=[C_V3 if k == "fall" else C_V2 for k in ks])
for b, v in zip(bars, share):
    ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{v:.0f}%",
             ha="center", fontsize=9)
ax2.set_ylabel("能量比 ≤ 0.40 的样本占比 (%)")
ax2.set_ylim(0, 110)
ax2.set_title("能被门控判为“安静”的比例（含跌倒 0%）", fontsize=11)
ax2.grid(axis="y", alpha=0.25)
fig2.text(0.5, 0.015,
          "原因：UT-HAR 的 250 帧是单个动作的切片，前后两半都在动；门控只在“跌倒后持续躺地”的实采连续流里才有意义。\n"
          "结论：该判定已改为可选开关（默认关闭），等自采连续数据到位再启用。",
          ha="center", fontsize=9.5, color="#444")

fig2.tight_layout(rect=(0, 0.06, 1, 0.92))
p2 = os.path.join(FIG, "v3_静止门控_实测结论.png")
fig2.savefig(p2, bbox_inches="tight")
print("saved", p2)
