# -*- coding: utf-8 -*-
"""训练 / 验证 / 测试主入口（v4 双通道）。

用法（版本目录下）::

    python -m src.train --model mobilelite --epochs 15 --aug
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn

from . import config, dataset, metrics
from .models import build_model, count_parameters


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, device, optimizer=None):
    is_train = optimizer is not None
    model.train(is_train)
    total_loss, correct, total = 0.0, 0, 0
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        if is_train:
            optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        if is_train:
            loss.backward()
            optimizer.step()
        total_loss += loss.item() * inputs.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += inputs.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    y_true, y_pred = [], []
    for inputs, labels in loader:
        inputs = inputs.to(device)
        outputs = model(inputs)
        y_pred.append(outputs.argmax(1).cpu().numpy())
        y_true.append(labels.numpy())
    return np.concatenate(y_true), np.concatenate(y_pred)


@torch.no_grad()
def measure_latency(model, device, rounds=30):
    model.eval()
    dummy = torch.zeros(1, config.INPUT_SHAPE[0], 250, 90, device=device)
    for _ in range(5):
        model(dummy)
    t0 = time.perf_counter()
    for _ in range(rounds):
        model(dummy)
    return (time.perf_counter() - t0) / rounds * 1000


def main():
    parser = argparse.ArgumentParser(description="CSI 人体姿态与跌倒检测 v4 双通道训练")
    parser.add_argument("--model", default="mobilelite", choices=["lenet", "mobilelite"])
    parser.add_argument("--epochs", type=int, default=config.DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    parser.add_argument("--channels", type=int, default=config.INPUT_SHAPE[0], choices=[1, 2])
    parser.add_argument("--tag", default="v4", help="权重与指标文件后缀，便于单/双通道对照")
    parser.add_argument("--save", default=os.path.join(config.ROOT_DIR, "checkpoints"))
    parser.add_argument("--aug", action="store_true", help="开启随机平移/时间伸缩增强")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device} | 模型: {args.model} | 通道: {args.channels} | 轮数: {args.epochs}")

    train_loader, val_loader, test_loader = dataset.load_ut_har(
        args.batch_size, aug=args.aug, channels=args.channels
    )
    model = build_model(args.model, config.NUM_CLASSES, in_channels=args.channels).to(device)
    params = count_parameters(model)
    print(f"可训练参数量: {params:,}")

    w = dataset.class_weights().to(device)
    criterion = nn.CrossEntropyLoss(weight=w)
    eval_criterion = nn.CrossEntropyLoss()

    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.momentum = 0.05

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val_acc = 0.0
    os.makedirs(args.save, exist_ok=True)
    ckpt_path = os.path.join(args.save, f"{args.model}_uthar.pt")
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, eval_criterion, device)
        dt = time.time() - t0
        print(f"Epoch {epoch:03d} | 训练 loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"验证 loss {val_loss:.4f} acc {val_acc:.4f} | {dt:.1f}s")
        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                        "val_loss": val_loss, "val_acc": val_acc, "seconds": round(dt, 1)})
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), ckpt_path)

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    y_true, y_pred = predict(model, test_loader, device)
    print("\n===== 测试集结果 =====")
    accuracy, fb, cm = metrics.evaluate(y_true, y_pred)

    latency = measure_latency(model, device)
    out = {
        "tag": args.tag,
        "model": args.model,
        "channels": args.channels,
        "channel_names": list(config.CHANNELS[: args.channels]),
        "params": int(params),
        "epochs": args.epochs,
        "aug": bool(args.aug),
        "best_val_acc": float(best_val_acc),
        "accuracy": float(accuracy),
        "fall": fb,
        "per_class": metrics.per_class_report(cm),
        "confusion": cm.tolist(),
        "latency_ms": round(float(latency), 2),
        "test_samples": int(len(y_true)),
        "wireless": config.WIRELESS,
        "history": history,
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    bench_dir = os.path.join(config.ROOT_DIR, "bench")
    os.makedirs(bench_dir, exist_ok=True)
    out_path = os.path.join(bench_dir, f"v4_eval_{args.model}_{args.tag}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n最优验证精度: {best_val_acc:.4f} | 前向耗时 {latency:.2f} ms")
    print(f"权重: {ckpt_path}\n指标: {out_path}")


if __name__ == "__main__":
    main()
