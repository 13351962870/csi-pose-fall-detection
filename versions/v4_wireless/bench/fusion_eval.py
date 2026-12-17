# -*- coding: utf-8 -*-
"""v4 双流融合评测：把 1 通道（纯幅度）与 2 通道（幅度+多普勒）两个流、两个骨干的
预测概率做决策级融合，权重在**验证集**上选，最终数字在**测试集**上报。

为什么这么设计：
    单看双通道早期融合，UT-HAR 上是不占优的（幅度流 91.2%，双通道 87.4%）。
    但两条流的错题并不完全重合，把概率平均一下往往能补回来。为了避免"在测试集上
    挑最好看的那组"这种作弊，权重网格只允许在验证集上选。

跑法（三环境变量齐全）：
    python -m bench.fusion_eval
输出：bench/fusion_eval.json
"""
import itertools
import json
import os

import numpy as np
import torch

from src import config, dataset, models

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "fusion_eval.json")

POOL = [
    ("mobilelite_1ch", "mobilelite", 1, "checkpoints_1ch"),
    ("mobilelite_2ch", "mobilelite", 2, "checkpoints"),
    ("lenet_1ch", "lenet", 1, "checkpoints_1ch"),
    ("lenet_2ch", "lenet", 2, "checkpoints"),
]


def probs_of(name, arch, ch, ckdir, x, bs=64):
    path = os.path.join(config.ROOT_DIR, ckdir, f"{arch}_uthar.pt")
    model = models.build_model(arch, len(config.UT_HAR_CLASSES), ch)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    xs = torch.from_numpy(np.ascontiguousarray(x[:, :ch]))
    out = []
    with torch.no_grad():
        for i in range(0, len(xs), bs):
            out.append(torch.softmax(model(xs[i: i + bs]), 1).numpy())
    return np.concatenate(out)


def macro_f1(y, p):
    f1s = []
    for c in range(len(config.UT_HAR_CLASSES)):
        tp = np.sum((p == c) & (y == c))
        fp = np.sum((p == c) & (y != c))
        fn = np.sum((p != c) & (y == c))
        prec = tp / (tp + fp + 1e-9)
        rec = tp / (tp + fn + 1e-9)
        f1s.append(2 * prec * rec / (prec + rec + 1e-9))
    return float(np.mean(f1s))


def summarize(tag, y, prob):
    p = prob.argmax(1)
    acc = float(np.mean(p == y))
    fall = config.UT_HAR_CLASSES.index("fall")
    tp = np.sum((p == fall) & (y == fall))
    rec = float(tp / (np.sum(y == fall) + 1e-9))
    f1 = macro_f1(y, p)
    return {"name": tag, "acc": round(acc, 4), "fall_recall": round(rec, 4), "macro_f1": round(f1, 4)}


def main():
    xv, yv = dataset._load_split("val", 2)
    xt, yt = dataset._load_split("test", 2)
    xv, yv, xt, yt = xv.numpy(), yv.numpy(), xt.numpy(), yt.numpy()

    pv, pt, singles = {}, {}, []
    for name, arch, ch, ckdir in POOL:
        if not os.path.exists(os.path.join(config.ROOT_DIR, ckdir, f"{arch}_uthar.pt")):
            print("skip (缺权重)", name)
            continue
        pv[name] = probs_of(name, arch, ch, ckdir, xv)
        pt[name] = probs_of(name, arch, ch, ckdir, xt)
        s = summarize(name, yt, pt[name])
        singles.append(s)
        print(json.dumps(s, ensure_ascii=False), flush=True)

    names = list(pv.keys())
    # 权重网格：0 / 0.5 / 1，至少一个非零；在验证集上选 macro-F1 最高的一组
    best = None
    for w in itertools.product([0.0, 0.5, 1.0], repeat=len(names)):
        if sum(w) == 0:
            continue
        wv = np.array(w) / sum(w)
        p = sum(wi * pv[n] for wi, n in zip(wv, names))
        f1 = macro_f1(yv, p.argmax(1))
        if best is None or f1 > best[0] + 1e-6:
            best = (f1, wv, p)
    f1_val, wv, _ = best
    p_fuse = sum(wi * pt[n] for wi, n in zip(wv, names))
    fused = summarize("fusion", yt, p_fuse)
    fused["weights"] = {n: round(float(wi), 3) for wi, n in zip(wv, names) if wi > 0}
    fused["val_macro_f1"] = round(f1_val, 4)
    print(json.dumps(fused, ensure_ascii=False), flush=True)

    res = {"singles": singles, "fusion": fused, "selection": "权重在验证集上按 macro-F1 网格搜索，测试集只报数"}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("JSON:", OUT)


if __name__ == "__main__":
    main()
