# -*- coding: utf-8 -*-
"""评估指标：整体精度、每类指标、混淆矩阵、跌倒专项二分类指标。"""
import numpy as np

from . import config


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int):
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def per_class_report(cm: np.ndarray):
    """根据混淆矩阵计算每类 precision / recall / f1。"""
    report = []
    for i in range(cm.shape[0]):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        report.append({
            "class": config.UT_HAR_CLASSES[i],
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": int(cm[i, :].sum()),
        })
    return report


def fall_binary_report(y_true: np.ndarray, y_pred: np.ndarray):
    """跌倒专项：把 fall(1) 当作正类，其余动作当作负类。"""
    fall = config.FALL_LABEL
    yt = (y_true == fall)
    yp = (y_pred == fall)
    tp = int(np.sum(yt & yp))
    fn = int(np.sum(yt & ~yp))
    fp = int(np.sum(~yt & yp))
    tn = int(np.sum(~yt & ~yp))
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    false_alarm = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "fall_recall": recall,            # 跌倒检出率（越高越好）
        "fall_precision": precision,
        "fall_f1": f1,
        "false_alarm_rate": false_alarm,   # 误报率（越低越好）
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
    }


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = config.NUM_CLASSES):
    """汇总打印整体精度、每类报告、混淆矩阵、跌倒专项指标。"""
    cm = confusion_matrix(y_true, y_pred, num_classes)
    accuracy = np.trace(cm) / cm.sum() if cm.sum() > 0 else 0.0
    print(f"\n整体准确率: {accuracy:.4f}  (样本数={int(cm.sum())})")

    print("\n每类指标:")
    print(f"{'类别':<12}{'精度':>8}{'召回':>8}{'F1':>8}{'样本':>8}")
    for r in per_class_report(cm):
        print(f"{r['class']:<12}{r['precision']:>8.3f}{r['recall']:>8.3f}"
              f"{r['f1']:>8.3f}{r['support']:>8}")

    fb = fall_binary_report(y_true, y_pred)
    print("\n跌倒专项 (fall vs 其余):")
    print(f"  跌倒检出率(召回): {fb['fall_recall']:.3f}  精度: {fb['fall_precision']:.3f}  "
          f"F1: {fb['fall_f1']:.3f}  误报率: {fb['false_alarm_rate']:.3f}")
    print(f"  TP={fb['tp']} FN={fb['fn']} FP={fb['fp']} TN={fb['tn']}")

    print("\n混淆矩阵 (行=真实, 列=预测):")
    header = "        " + " ".join(f"{c[:6]:>7}" for c in config.UT_HAR_CLASSES)
    print(header)
    for i, row in enumerate(cm):
        print(f"{config.UT_HAR_CLASSES[i][:6]:<8}" + " ".join(f"{v:>7}" for v in row))
    return accuracy, fb, cm
