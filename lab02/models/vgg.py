from torch import nn

from .layers import conv_block


# 每个块为 (卷积层数, 输出通道数)；块末 2×2 最大池化使尺寸减半：28 → 14 → 7 → 3。
# 相比原版 VGG-11 的 5 个块和 64–512 通道，这里只保留 3 个块并把通道缩小到约 1/4–1/2。
DEFAULT_ARCH = ((1, 32), (2, 64), (2, 128))


class VGG(nn.Module):
    def __init__(self, arch=DEFAULT_ARCH, batch_norm=False, hidden=512,
                 dropout=0.5, num_classes=10):
        super().__init__()
        layers = []
        in_channels = 1
        for num_convs, out_channels in arch:
            for _ in range(num_convs):
                layers.append(conv_block(
                    in_channels, out_channels, 3, padding=1,
                    batch_norm=batch_norm,
                ))
                in_channels = out_channels
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        self.features = nn.Sequential(*layers)

        side = 28
        for _ in arch:
            side //= 2

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_channels * side * side, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))
