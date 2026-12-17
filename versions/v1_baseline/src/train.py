# -*- coding: utf-8 -*-
"""训练 / 验证 / 测试主入口。

用法（在项目根目录）::

    python -m src.train --model lenet --epochs 30
    python -m src.train --model mobilelite --epochs 30
"""
import argparse
import os
import random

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


def main():
    parser = argparse.ArgumentParser(description="CSI 人体姿态与跌倒检测初版训练")
    parser.add_argument("--model", default="lenet", choices=["lenet", "mobilelite"])
    parser.add_argument("--epochs", type=int, default=config.DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    parser.add_argument("--save", default=os.path.join(config.ROOT_DIR, "checkpoints"))
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device} | 模型: {args.model} | 轮数: {args.epochs}")

    train_loader, val_loader, test_loader = dataset.load_ut_har(args.batch_size)
    model = build_model(args.model, config.NUM_CLASSES).to(device)
    print(f"可训练参数量: {count_parameters(model):,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val_acc = 0.0
    os.makedirs(args.save, exist_ok=True)
    ckpt_path = os.path.join(args.save, f"{args.model}_uthar.pt")

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        print(f"Epoch {epoch:03d} | 训练 loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"验证 loss {val_loss:.4f} acc {val_acc:.4f}")
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), ckpt_path)

    # 加载最优权重，在测试集上评估
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    y_true, y_pred = predict(model, test_loader, device)
    print("\n===== 测试集结果 =====")
    metrics.evaluate(y_true, y_pred)
    print(f"\n最优验证精度: {best_val_acc:.4f} | 权重已保存: {ckpt_path}")


if __name__ == "__main__":
    main()
