import torch
from torch import nn

from .layers import conv_block


class Inception(nn.Module):
    """四条并行路径：1×1；1×1→3×3；1×1→5×5；3×3 最大池化→1×1，按通道拼接。"""

    def __init__(self, in_channels, c1, c2, c3, c4, batch_norm=False):
        super().__init__()
        self.p1 = conv_block(in_channels, c1, 1, batch_norm=batch_norm)
        self.p2 = nn.Sequential(
            conv_block(in_channels, c2[0], 1, batch_norm=batch_norm),
            conv_block(c2[0], c2[1], 3, padding=1, batch_norm=batch_norm),
        )
        self.p3 = nn.Sequential(
            conv_block(in_channels, c3[0], 1, batch_norm=batch_norm),
            conv_block(c3[0], c3[1], 5, padding=2, batch_norm=batch_norm),
        )
        self.p4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            conv_block(in_channels, c4, 1, batch_norm=batch_norm),
        )
        self.out_channels = c1 + c2[1] + c3[1] + c4

    def forward(self, x):
        return torch.cat([self.p1(x), self.p2(x), self.p3(x), self.p4(x)], dim=1)


class GoogLeNet(nn.Module):
    """面向 28×28 输入的精简 GoogLeNet。

    原版共 9 个 Inception 块、首层 7×7/步幅 2；这里用 3×3 首层、只保留 4 个 Inception 块，
    通道数约为原版前几个块的一半。尺寸变化：28 → 14 → 7 → 全局平均池化。
    """

    def __init__(self, batch_norm=False, num_classes=10):
        super().__init__()
        bn = batch_norm
        self.stem = nn.Sequential(
            conv_block(1, 32, 3, padding=1, batch_norm=bn),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),        # 28 → 14
            conv_block(32, 32, 1, batch_norm=bn),
            conv_block(32, 96, 3, padding=1, batch_norm=bn),
        )
        a = Inception(96, 32, (48, 64), (8, 16), 16, bn)              # → 128
        b = Inception(a.out_channels, 64, (64, 96), (16, 48), 32, bn)  # → 240
        c = Inception(b.out_channels, 96, (48, 104), (8, 24), 32, bn)  # → 256
        d = Inception(c.out_channels, 80, (56, 112), (12, 32), 32, bn)  # → 256
        self.inceptions = nn.Sequential(
            a,
            b,
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),        # 14 → 7
            c,
            d,
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(d.out_channels, num_classes),
        )

    def forward(self, x):
        return self.head(self.inceptions(self.stem(x)))
