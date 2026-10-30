from torch import nn


def conv_block(in_channels, out_channels, kernel_size, stride=1, padding=0,
               batch_norm=False):
    """卷积 → (可选 BatchNorm) → ReLU；启用 BN 时卷积不再使用偏置。"""
    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            bias=not batch_norm,
        ),
        nn.BatchNorm2d(out_channels) if batch_norm else nn.Identity(),
        nn.ReLU(inplace=True),
    )
