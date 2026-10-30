from torch import nn

from .layers import conv_block


def nin_block(in_channels, out_channels, kernel_size, padding, batch_norm):
    """一个普通卷积后接两个 1×1 卷积，相当于在每个像素位置上做逐通道的全连接。"""
    return nn.Sequential(
        conv_block(in_channels, out_channels, kernel_size, padding=padding,
                   batch_norm=batch_norm),
        conv_block(out_channels, out_channels, 1, batch_norm=batch_norm),
        conv_block(out_channels, out_channels, 1, batch_norm=batch_norm),
    )


class NiN(nn.Module):
    """面向 28×28 输入的窄版 NiN：去掉原版 11×11/步幅 4 的首层，通道缩小到 32–128。

    尺寸变化：28 → 池化 13 → 池化 6 → 池化 2，最后一个 NiN 块输出 10 个通道，
    经全局平均池化直接得到类别分数，不使用全连接层。
    """

    def __init__(self, batch_norm=False, dropout=0.5, num_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nin_block(1, 32, 5, 2, batch_norm),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nin_block(32, 64, 5, 2, batch_norm),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nin_block(64, 128, 3, 1, batch_norm),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Dropout(dropout),
            # 输出层不加 BN，保持类别分数的尺度由卷积直接给出。
            nin_block(128, num_classes, 3, 1, batch_norm=False),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )

    def forward(self, x):
        return self.net(x)
