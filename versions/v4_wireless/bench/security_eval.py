# -*- coding: utf-8 -*-
"""v4 安全评测：信道指纹可信度、重放/伪造拦截、对抗扰动与两类防御。

为什么单独写一个评测脚本：
    网页上的安全演练是"给你看一个例子"，答辩时老师一定会问"到底拦得住多少"。
    这个脚本把三个数字跑出来，写进 bench/security_eval.json，图表进 figures/。

跑法（三个环境变量必须齐全）：
    $env:PYTHONPATH=版本目录; $env:CSI_ROOT=版本目录; $env:CSI_DATA=项目根\Data
    python -m bench.security_eval --channels 2
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from src import config, dataset, models, security

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_JSON = os.path.join(HERE, "security_eval.json")
FIG = os.path.join(config.ROOT_DIR, "figures", "v4_安全评测.png")


def load_model(channels, name="fusion"):
    """直接复用网页的模型装载，保证"被攻击的就是线上跑的那个模型"。"""
    from web import app as webapp

    return webapp.get_model(name)


def forged_variant(amp):
    """伪造注入：子载波顺序打乱 + 叠一段窄带干扰，模仿"灌一段假 CSI 进来"。"""
    x = np.asarray(amp, dtype=np.float64).reshape(250, 90)
    perm = np.random.RandomState(7).permutation(90)
    y = x[:, perm]
    t = np.arange(250)[:, None]
    y = y + 0.12 * np.sin(2 * np.pi * 0.17 * t) * np.cos(np.linspace(0, 6, 90))[None, :]
    return y


def eval_fingerprint(x_test, n_reg=30, n_eval=150):
    """注册 n_reg 个真窗口，然后看真/假两类的距离分布与判定率。"""
    reg, evals = x_test[:n_reg], x_test[n_reg: n_reg + n_eval]
    rng = np.random.RandomState(0)
    order = rng.permutation(len(evals))
    evals = evals[order]

    reg_obj = security.LinkRegistry("eval")
    reg_obj.add(reg)
    # 直接用注册库自己算出来的阈值（与网页 /api/security/register 完全同一条规则，
    # 不在这里偷看伪造样本去调参）
    thr = float(reg_obj.threshold)
    d_genuine = [float(reg_obj._mahal(security.channel_fingerprint(a)[None, :])[0]) for a in evals]

    d_forged = [float(reg_obj._mahal(security.channel_fingerprint(forged_variant(a))[None, :])[0])
                for a in evals[:80]]

    acc_genuine = float(np.mean(np.array(d_genuine) <= thr))
    rej_forged = float(np.mean(np.array(d_forged) > thr))

    # 重放：把注册窗口原样再送一遍
    replay_hit = 0
    for a in reg[:10]:
        v = reg_obj.check(a)
        replay_hit += int(v["verdict"] == "replay")

    # AUC（真 vs 假，按距离）
    pairs = [(d, 1) for d in d_genuine] + [(d, 0) for d in d_forged]
    pos = [s for s, l in pairs if l == 1]
    neg = [s for s, l in pairs if l == 0]
    auc = float(np.mean([[1.0 if p < n else 0.5 if p == n else 0.0 for n in neg] for p in pos]))

    return {
        "registered_windows": n_reg,
        "threshold": round(thr, 3),
        "genuine_accept_rate": round(acc_genuine, 4),
        "forged_reject_rate": round(rej_forged, 4),
        "replay_detect_rate": round(replay_hit / 10.0, 4),
        "distance_genuine_mean": round(float(np.mean(d_genuine)), 3),
        "distance_forged_mean": round(float(np.mean(d_forged)), 3),
        "auc": round(auc, 4),
        "dist_genuine": [round(d, 3) for d in d_genuine],
        "dist_forged": [round(d, 3) for d in d_forged],
    }


def eval_attack(model, x_test, y_test, n=100, eps_list=(0.01, 0.02, 0.05, 0.10, 0.20, 0.30)):
    """FGSM / PGD 攻击成功率，以及两种防御的效果。"""
    idx = np.arange(n)
    ref_rough = float(np.median([security.channel_fingerprint(a)[-3] for a in x_test[:30]]))
    rows = []
    for eps in eps_list:
        ok_f = ok_p = ok_p_smooth = 0
        det_adv = det_clean = 0
        for i in idx:
            a = x_test[i]
            clean_pred = int(torch.softmax(model(security._to_tensor(a)), 1).argmax())
            xf = security.fgsm(model, a, eps=eps)
            pf = int(torch.softmax(model(xf), 1).argmax())
            ok_f += int(pf != clean_pred)

            xp = security.pgd(model, a, eps=eps, steps=6)
            pp = int(torch.softmax(model(xp), 1).argmax())
            ok_p += int(pp != clean_pred)

            adv_amp = xp[0, 0].numpy()
            xs = security.smooth_defense(adv_amp, k=3)
            ps = int(torch.softmax(model(security._to_tensor(xs)), 1).argmax())
            ok_p_smooth += int(ps == clean_pred)

            det_adv += int(security.tamper_score(adv_amp, ref_rough)["suspicious"])
            det_clean += int(security.tamper_score(a, ref_rough)["suspicious"])
        rows.append({
            "eps": eps,
            "fgsm_asr": round(ok_f / n, 4),
            "pgd_asr": round(ok_p / n, 4),
            "pgd_asr_after_smooth": round(1 - ok_p_smooth / n, 4),
            "tamper_detect_adv": round(det_adv / n, 4),
            "tamper_false_alarm": round(det_clean / n, 4),
        })
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    return rows


def draw(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for f in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC"):
        if any(x.name == f for x in font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [f]
            break
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1))
    fp = res["fingerprint"]
    ax = axes[0]
    bins = np.linspace(0, max(fp["dist_forged"]) * 1.05, 26)
    ax.hist(fp["dist_genuine"], bins=bins, alpha=.75, label="真窗口", color="#2f6fd0")
    ax.hist(fp["dist_forged"], bins=bins, alpha=.75, label="伪造注入", color="#d0452f")
    ax.axvline(fp["threshold"], ls="--", c="#333", lw=1.2)
    ax.text(fp["threshold"], ax.get_ylim()[1] * .88, f" 阈值 {fp['threshold']:.1f}", fontsize=8)
    ax.set_title("信道指纹马氏距离分布", fontsize=11)
    ax.set_xlabel("距离")
    ax.set_ylabel("窗口数")
    ax.legend(fontsize=8)

    ax = axes[1]
    eps = [r["eps"] for r in res["attack"]]
    ax.plot(eps, [r["fgsm_asr"] for r in res["attack"]], "o-", label="FGSM 攻击成功率")
    ax.plot(eps, [r["pgd_asr"] for r in res["attack"]], "s-", label="PGD 攻击成功率")
    ax.plot(eps, [r["pgd_asr_after_smooth"] for r in res["attack"]], "^--", label="PGD + 3帧平滑")
    ax.set_xlabel("扰动上限 ε（L∞）")
    ax.set_ylabel("成功率")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("对抗扰动与平滑防御", fontsize=11)
    ax.legend(fontsize=8)
    ax.grid(alpha=.3)

    ax = axes[2]
    ax.plot(eps, [r["tamper_detect_adv"] for r in res["attack"]], "o-", label="对抗样本检出率")
    ax.plot(eps, [r["tamper_false_alarm"] for r in self_attack_fa(res)], "^--", label="干净样本误报率")
    ax.set_xlabel("扰动上限 ε")
    ax.set_ylabel("比例")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("高频能量比篡改检测", fontsize=11)
    ax.legend(fontsize=8)
    ax.grid(alpha=.3)

    fig.suptitle("v4 无线感知安全评测（信道指纹 / 对抗扰动 / 篡改检测）", fontsize=13)
    fig.tight_layout()
    os.makedirs(os.path.dirname(FIG), exist_ok=True)
    fig.savefig(FIG, dpi=170)
    print("图:", FIG)


def self_attack_fa(res):
    return res["attack"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--channels", type=int, default=config.INPUT_SHAPE[0], choices=[1, 2])
    ap.add_argument("--n", type=int, default=60)
    args = ap.parse_args()

    t0 = time.time()
    x_tr, y_tr = dataset._load_split("train", args.channels)
    x_te, y_te = dataset._load_split("test", args.channels)
    x_te, y_te = x_te.numpy(), y_te.numpy()
    amp_te = x_te[:, 0]  # 安全模块只碰幅度通道，多普勒由流水线自动重建

    model = load_model(args.channels)
    res = {"channels": args.channels, "model": "fusion", "n_attack": args.n}
    res["fingerprint"] = eval_fingerprint(amp_te)
    print(json.dumps(res["fingerprint"], ensure_ascii=False)[:400], flush=True)
    res["attack"] = eval_attack(model, amp_te, y_te, n=args.n)
    res["elapsed_s"] = round(time.time() - t0, 1)

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("JSON:", OUT_JSON)
    draw(res)


if __name__ == "__main__":
    main()
