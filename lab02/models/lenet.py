import torch
from torch import nn

class LeNet(nn.Module):
    def __init__(
            self,
            activation="sigmoid",
            batch_norm=False,
            first_kernel_size=5,
            channels=(6, 16),
            pooling="avg",
    ):
        super().__init__()
        activation_layer={
            "sigmoid":nn.Sigmoid,
            "relu":nn.ReLU
        }[activation]

        pooling_layer={
            "avg":nn.AvgPool2d,
            "max":nn.MaxPool2d,
        }[pooling]

        c1,c2=channels

        self.features=nn.Sequential(
            nn.Conv2d(
                in_channels=1,
                out_channels=c1,
                kernel_size=first_kernel_size,
                padding=first_kernel_size//2
            ),
            nn.BatchNorm2d(c1)if batch_norm else nn.Identity(),
            activation_layer(),
            pooling_layer(kernel_size=2,stride=2),

            nn.Conv2d(
                in_channels=c1,
                out_channels=c2,
                kernel_size=5,
            ),
            nn.BatchNorm2d(c2)if batch_norm else nn.Identity(),
            activation_layer(),
            pooling_layer(kernel_size=2,stride=2),
        )

        self.classifier=nn.Sequential(
            nn.Flatten(),
            nn.Linear(c2 * 5 * 5, 120),
            nn.BatchNorm1d(120) if batch_norm else nn.Identity(),
            activation_layer(),

            nn.Linear(120, 84),
            nn.BatchNorm1d(84) if batch_norm else nn.Identity(),
            activation_layer(),

            nn.Linear(84, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))
