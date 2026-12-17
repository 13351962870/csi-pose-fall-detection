# -*- coding: utf-8 -*-
"""生成 v3 中期汇报三个创新点页所需的素材（图表 + 代码截图）。

产物（写到 versions/v3_improved/figures/）：
  fig_v3_p1_recall.png   逐类召回：v2 基线 vs v3 改进（MobileLite）
  fig_v3_p2_shift.png    窗口平移鲁棒性：v2 vs v3
  fig_v3_p3_phase.png    相位净化前后（合成 CSI 验证）
  code_v3_p1.png         models.py 改动段（含行号）
  code_v3_p2.png         dataset.py 改动段（含行号）
  code_v3_p3.png         csi_capture.py 改动段（含行号）
  assets_v3_ppt_metrics.json  本脚本算出的全部数字，供 PPT 文字引用

运行：python versions/_bench/make_v3_ppt_assets.py
"""
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # 项目根
V3 = os.path.join(ROOT, "versions", "v3_improved")
BENCH = os.path.join(ROOT, "versions", "_bench")
FIG = os.path.join(V3, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams["font.family"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

BLUE = "#2563EB"
GRAY = "#94A3B8"
INK = "#1F2937"
LIGHT = "#DBEAFE"

CLS_CN = ["躺下", "跌倒", "走路", "捡起", "跑步", "坐下", "站起"]


# ---------------------------------------------------------------- 图 1 逐类召回
def fig_recall():
    v2 = json.load(open(os.path.join(BENCH, "diag.json"), encoding="utf-8"))["mobilelite"]["per_class"]
    v3 = json.load(open(os.path.join(BENCH, "v3_eval_final.json"), encoding="utf-8"))["mobilelite"]["per_class"]
    keys = ["lie", "fall", "walk", "pickup", "run", "sit", "stand"]
    a = [v2[k]["recall"] * 100 for k in keys]
    b = [v3[k]["recall"] * 100 for k in keys]

    fig, ax = plt.subplots(figsize=(7.4, 3.3), dpi=220)
    x = np.arange(len(keys))
    w = 0.38
    ax.bar(x - w / 2, a, w, color=GRAY, label="v2 基线")
    ax.bar(x + w / 2, b, w, color=BLUE, label="v3 改进")
    for xi, ai, bi in zip(x, a, b):
        ax.text(xi - w / 2, ai + 1.2, f"{ai:.1f}", ha="center", va="bottom", fontsize=7.5, color="#6B7280")
        ax.text(xi + w / 2, bi + 1.2, f"{bi:.1f}", ha="center", va="bottom", fontsize=7.5, color=BLUE)
    ax.set_xticks(x)
    ax.set_xticklabels(CLS_CN, fontsize=9, color=INK)
    ax.set_ylim(50, 113)
    ax.set_ylabel("召回率 %", fontsize=9, color=INK)
    ax.tick_params(axis="y", labelsize=8, colors="#6B7280")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#CBD5E1")
    ax.grid(axis="y", color="#E5E7EB", lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8.5, frameon=False, loc="upper left", ncol=2)
    # 突出两个弱类
    for i in (5, 6):
        ax.axvspan(i - 0.5, i + 0.5, color=LIGHT, alpha=0.55, zorder=0)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(FIG, "fig_v3_p1_recall.png"), facecolor="white")
    plt.close(fig)
    return {"v2": dict(zip(keys, [round(v, 1) for v in a])),
            "v3": dict(zip(keys, [round(v, 1) for v in b]))}


# ---------------------------------------------------------------- 图 2 平移鲁棒
def fig_shift():
    diag = json.load(open(os.path.join(BENCH, "diag.json"), encoding="utf-8"))["mobilelite"]
    v3 = json.load(open(os.path.join(BENCH, "v3_eval_final.json"), encoding="utf-8"))["mobilelite"]
    offs = [-50, -25, 0, 25, 50]
    a = [diag["shift"][str(-50)]["acc"] * 100, diag["shift"][str(-25)]["acc"] * 100,
         diag["base_acc"] * 100, diag["shift"]["25"]["acc"] * 100, diag["shift"]["50"]["acc"] * 100]
    b = [v3["shift"][str(-50)]["acc"] * 100, v3["shift"][str(-25)]["acc"] * 100,
         v3["acc"] * 100, v3["shift"]["25"]["acc"] * 100, v3["shift"]["50"]["acc"] * 100]

    fig, ax = plt.subplots(figsize=(7.4, 3.2), dpi=220)
    ax.plot(offs, a, "-o", color=GRAY, lw=2, ms=5, label="v2 基线")
    ax.plot(offs, b, "-o", color=BLUE, lw=2.4, ms=5.5, label="v3 改进")
    ax.fill_between(offs, a, b, color=LIGHT, alpha=0.55)
    ax.annotate(f"最差点 {min(a):.1f}%", (offs[int(np.argmin(a))], min(a)),
                textcoords="offset points", xytext=(6, -14), fontsize=8, color="#6B7280")
    ax.annotate(f"{min(b):.1f}%", (offs[0], b[0]), textcoords="offset points",
                xytext=(4, 8), fontsize=8.5, color=BLUE)
    ax.set_xticks(offs)
    ax.set_xticklabels([f"{o:+d}" if o else "0（原窗口）" for o in offs], fontsize=8.5, color=INK)
    ax.set_xlabel("整段信号平移帧数", fontsize=9, color=INK)
    ax.set_ylabel("整体准确率 %", fontsize=9, color=INK)
    ax.set_ylim(86, 98)
    ax.tick_params(axis="y", labelsize=8, colors="#6B7280")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#CBD5E1")
    ax.grid(color="#E5E7EB", lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8.5, frameon=False, loc="lower center", ncol=2)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(FIG, "fig_v3_p2_shift.png"), facecolor="white")
    plt.close(fig)
    return {"v2": dict(zip([str(o) for o in offs], [round(v, 1) for v in a])),
            "v3": dict(zip([str(o) for o in offs], [round(v, 1) for v in b]))}


# ---------------------------------------------------------------- 图 3 相位净化
def fig_phase():
    sys.path.insert(0, V3)
    from src.csi_capture import sanitize_phase  # noqa: E402

    rng = np.random.default_rng(7)
    n_sub, n_tx, n_rx = 30, 3, 3
    idx = np.arange(n_sub, dtype=np.float32)

    # 干扰项（两帧共用）：收发端公共相位偏移 + 采样时钟/频偏造成的子载波斜率
    base = rng.uniform(-1.2, 1.2, size=(1, n_tx, n_rx))
    slope = rng.uniform(0.15, 0.28, size=(1, n_tx, n_rx))
    amp = rng.uniform(0.6, 1.4, (n_sub, n_tx, n_rx))
    # 人体运动引起的相位变化：各天线路径长度不同，幅度系数不同
    coef = np.array([1.0, 0.62, 0.38], dtype=np.float32)[None, None, :]
    shape = np.exp(-((idx - 15) ** 2) / (2 * 5.0 ** 2))[:, None, None]
    motion = 0.8 * coef * shape                                       # (30, ntx, nrx)

    def make_frame(motion_rad):
        ph = (base + slope * idx[:, None, None] + motion_rad
              + rng.normal(0, 0.05, (n_sub, n_tx, n_rx)))
        ph = (ph + np.pi) % (2 * np.pi) - np.pi                       # 卷绕到 [-pi, pi]
        return amp * np.exp(1j * ph)

    fA = make_frame(np.zeros_like(motion))
    fB = make_frame(motion)

    def raw_phase(csi):
        return np.unwrap(np.angle(csi), axis=0)

    def slope_std_of(ph):
        """ph: (30, ntx, nrx)。返回平均斜率绝对值、平均跨子载波标准差。"""
        sl, sd = [], []
        for t in range(ph.shape[1]):
            for r in range(ph.shape[2]):
                y = ph[:, t, r]
                a, _ = np.polyfit(idx, y, 1)
                sl.append(abs(a))
                sd.append(y.std())
        return float(np.mean(sl)), float(np.mean(sd))

    raw_slope, raw_std = slope_std_of(raw_phase(fA))
    _, phA = sanitize_phase(fA)
    _, phB = sanitize_phase(fB)
    clean_slope, clean_std = slope_std_of(phA[:, :, None])

    # 动作保留：净化后两帧的相位差 与 理想运动分量（同一净化管线下的真值）比
    ideal = np.diff(motion[:, :, :], axis=2)[:, :, 0]
    measured = phB - phA
    keep = float(np.abs(measured).max() / np.abs(ideal).max())

    # 画图：左=单帧相位曲线，右=指标条形
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0), dpi=220,
                             gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    ax.plot(idx, raw_phase(fA)[:, 0, 0], "-", color=GRAY, lw=1.8, label="原始相位（去卷绕）")
    ax.plot(idx, phA[:, 0], "-", color=BLUE, lw=2.2, label="净化后（去斜率 + 天线差）")
    ax.axhline(0, color="#E5E7EB", lw=1, zorder=0)
    ax.set_xlabel("子载波序号", fontsize=9, color=INK)
    ax.set_ylabel("相位 rad", fontsize=9, color=INK)
    ax.tick_params(labelsize=8, colors="#6B7280")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    ax.set_title("同一帧：相位被时钟斜率拉成一条斜线", fontsize=9.5, color=INK, pad=6)

    ax = axes[1]
    labels = ["斜率\nrad/子载波", "跨子载波标准差\nrad"]
    before = [raw_slope, raw_std]
    after = [clean_slope, clean_std]
    xx = np.arange(2)
    ax.bar(xx - 0.19, before, 0.36, color=GRAY, label="净化前")
    ax.bar(xx + 0.19, after, 0.36, color=BLUE, label="净化后")
    for xi, v in zip(xx - 0.19, before):
        ax.text(xi, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color="#6B7280")
    for xi, v in zip(xx + 0.19, after):
        ax.text(xi, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color=BLUE)
    ax.set_xticks(xx)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, max(before) * 1.28)
    ax.tick_params(axis="y", labelsize=8, colors="#6B7280")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#E5E7EB", lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    ax.set_title("干扰被压掉，运动信息保留", fontsize=9.5, color=INK, pad=6)
    fig.tight_layout(pad=0.5)
    fig.savefig(os.path.join(FIG, "fig_v3_p3_phase.png"), facecolor="white")
    plt.close(fig)

    return {"raw_slope": round(raw_slope, 3), "clean_slope": round(clean_slope, 3),
            "raw_std": round(raw_std, 3), "clean_std": round(clean_std, 3),
            "std_drop_pct": round((1 - clean_std / raw_std) * 100, 1),
            "motion_keep_pct": round(keep * 100, 1)}


# ---------------------------------------------------------------- 代码截图
FONT_CODE = "C:/Windows/Fonts/consola.ttf"
FONT_CJK = "C:/Windows/Fonts/msyh.ttc"


def _runs(s):
    """把一行切成 ASCII 段与中文段，分别用等宽字体和中文字体渲染。"""
    out, buf, cur = [], "", None
    for ch in s:
        flag = ord(ch) > 127
        if cur is None or flag == cur:
            buf += ch
        else:
            out.append((cur, buf))
            buf = ch
        cur = flag
    if buf:
        out.append((cur, buf))
    return out


def code_shot(rel_path, start, end, hi, out_name):
    """把 rel_path 的第 start..end 行渲染成截图，hi 中的行号加高亮底色。"""
    path = os.path.join(V3, rel_path.replace("/", os.sep))
    lines = open(path, encoding="utf-8").read().splitlines()
    seg = [(n, lines[n - 1].expandtabs(4)) for n in range(start, end + 1)]

    fs = 26          # 字号（像素）
    lh = 38          # 行高
    pad = 26
    gutter = 66      # 行号栏宽
    f_code = ImageFont.truetype(FONT_CODE, fs)
    f_cjk = ImageFont.truetype(FONT_CJK, fs - 3)
    f_num = ImageFont.truetype(FONT_CODE, fs - 4)

    probe = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    widths = [sum(probe.textlength(t, font=(f_cjk if cjk else f_code)) for cjk, t in _runs(s))
              for _, s in seg]
    W = gutter + int(max(widths)) + pad * 2 + 14
    H = lh * len(seg) + pad * 2

    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, gutter, H], fill=(241, 245, 249))
    for i, (n, s) in enumerate(seg):
        y = pad + i * lh
        if n in hi:
            d.rectangle([gutter + 2, y - 3, W - 6, y + lh - 8], fill=(219, 234, 254))
            d.rectangle([gutter + 2, y - 3, gutter + 6, y + lh - 8], fill=(37, 99, 235))
        d.text((gutter - 14, y), str(n), font=f_num, fill=(148, 163, 184), anchor="ra")
        x = gutter + 12
        for cjk, chunk in _runs(s):
            f = f_cjk if cjk else f_code
            d.text((x, y), chunk, font=f, fill=(30, 41, 59))
            x += d.textlength(chunk, font=f)
    out = os.path.join(FIG, out_name)
    img.save(out)
    return {"file": out_name, "w": W, "h": H, "ratio": round(W / H, 3), "lines": len(seg)}


if __name__ == "__main__":
    res = {}
    res["recall"] = fig_recall()
    res["shift"] = fig_shift()
    res["phase"] = fig_phase()
    res["code1"] = code_shot("src/models.py", 74, 91, {88, 89, 90}, "code_v3_p1.png")
    res["code2"] = code_shot("src/dataset.py", 60, 76, {69, 70, 71, 72, 73, 74, 75}, "code_v3_p2.png")
    res["code3"] = code_shot("src/csi_capture.py", 62, 71, {65, 66, 67, 68, 69}, "code_v3_p3.png")
    json.dump(res, open(os.path.join(FIG, "assets_v3_ppt_metrics.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
