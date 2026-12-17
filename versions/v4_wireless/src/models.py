# -*- coding: utf-8 -*-
"""轻量级分类模型（v4：双通道输入）。

输入张量形状 (batch, 2, 250, 90)：通道 0 幅度、通道 1 瞬时多普勒。
两个骨干的第一层卷积都按 config.INPUT_SHAPE[0] 决定输入通道数，
所以同一份代码既能跑单通道基线，也能跑双通道。
"""
import torch
import torch.nn as nn

from . import config

IN_CH = config.INPUT_SHAPE[0]


class LeNetCNN(nn.Module):
    """三层卷积的轻量 CNN（结构对齐 SenseFi UT-HAR LeNet）。"""

    def __init__(self, num_classes: int = 7, in_channels: int = IN_CH):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=7, stride=(3, 1)),
            nn.ReLU(True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=(5, 4), stride=(2, 2), padding=(1, 0)),
            nn.ReLU(True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 96, kernel_size=(3, 3), stride=1),
            nn.ReLU(True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(96 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.encoder(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


class DepthwiseSeparableConv(nn.Module):
    """深度可分离卷积：depthwise 逐通道卷积 + pointwise 1x1 卷积。"""

    def __init__(self, in_ch: int, out_ch: int, kernel_size, stride, padding=0):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_ch, in_ch, kernel_size=kernel_size, stride=stride,
            padding=padding, groups=in_ch, bias=False,
        )
        self.pointwise = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(True)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return self.act(self.bn(x))


class MobileLiteCNN(nn.Module):
    """基于深度可分离卷积的超轻量 CNN，参数量低于 LeNetCNN。"""

    def __init__(self, num_classes: int = 7, in_channels: int = IN_CH):
        super().__init__()
        self.encoder = nn.Sequential(
            DepthwiseSeparableConv(in_channels, 16, kernel_size=7, stride=(3, 1), padding=(3, 0)),
            nn.MaxPool2d(2),
            DepthwiseSeparableConv(16, 32, kernel_size=5, stride=(2, 2), padding=(2, 1)),
            nn.MaxPool2d(2),
            DepthwiseSeparableConv(32, 64, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(2),
        )
        # 时间维 mean+std 统计池化（64 → 128 维），保留"先动哪个方向"的顺序信息
        self.pool = None
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        x = self.encoder(x)
        mu = x.mean(dim=(2, 3))
        sd = x.var(dim=(2, 3), unbiased=False).clamp_min(1e-6).sqrt()
        x = torch.cat([mu, sd], dim=1)
        return self.classifier(x)


def build_model(name: str, num_classes: int = 7, in_channels: int = IN_CH) -> nn.Module:
    name = name.lower()
    if name in ("lenet", "lenetcnn", "cnn"):
        return LeNetCNN(num_classes, in_channels)
    if name in ("mobilelite", "mobilelitecnn", "mobile"):
        return MobileLiteCNN(num_classes, in_channels)
    raise ValueError(f"未知模型: {name}，可选 lenet / mobilelite")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
