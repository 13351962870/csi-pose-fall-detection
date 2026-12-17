# -*- coding: utf-8 -*-
"""推理脚本：加载训练好的权重，在测试集上输出动作类别与跌倒告警。

用法::

    python -m src.predict --model lenet
"""
import argparse
import os

import numpy as np
import torch

from . import config, dataset, metrics
from .models import build_model


def alert(label_idx: int, score: float):
    """根据预测类别生成告警信息。"""
    name = config.UT_HAR_CLASSES[label_idx]
    if label_idx == config.FALL_LABEL:
        return f"⚠ 跌倒告警: 预测={name} 置信度={score:.3f}"
    return f"正常动作: 预测={name} 置信度={score:.3f}"


def main():
    parser = argparse.ArgumentParser(description="CSI 跌倒检测推理")
    parser.add_argument("--model", default="lenet", choices=["lenet", "mobilelite"])
    parser.add_argument("--ckpt", default=None, help="权重路径，默认 checkpoints/<model>_uthar.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = args.ckpt or os.path.join(config.ROOT_DIR, "checkpoints", f"{args.model}_uthar.pt")

    model = build_model(args.model, config.NUM_CLASSES).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()

    _, _, test_loader = dataset.load_ut_har(batch_size=256)
    y_true, y_pred, y_score = [], [], []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            probs = torch.softmax(model(inputs), dim=1)
            y_pred.append(probs.argmax(1).cpu().numpy())
            y_score.append(probs.max(1).values.cpu().numpy())
            y_true.append(labels.numpy())

    y_true = np.concatenate(y_true)
    y_pred = np.concatenate(y_pred)
    y_score = np.concatenate(y_score)

    metrics.evaluate(y_true, y_pred)

    # 打印前 10 条样本的告警结果
    print("\n前 10 条样本推理示例:")
    for i in range(10):
        print(f"  样本{i}: 真实={config.UT_HAR_CLASSES[y_true[i]]:<10} "
              f"{alert(y_pred[i], y_score[i])}")


if __name__ == "__main__":
    main()
