"""LeNet 模型定义、参数初始化（4.8.2 & 5.2.2 节）与参数分组。"""
import torch
from torch import nn


class LeNet(nn.Module):
    def __init__(self, activation="relu", batch_norm=False,
                 first_kernel_size=5, channels=(6, 16), pooling="avg"):
        super().__init__()
        act_cls = {"sigmoid": nn.Sigmoid, "relu": nn.ReLU}[activation]
        pool_cls = {"avg": nn.AvgPool2d, "max": nn.MaxPool2d}[pooling]
        c1, c2 = channels

        self.features = nn.Sequential(
            nn.Conv2d(1, c1, first_kernel_size, padding=first_kernel_size // 2),
            nn.BatchNorm2d(c1) if batch_norm else nn.Identity(),
            act_cls(),
            pool_cls(kernel_size=2, stride=2),
            nn.Conv2d(c1, c2, 5),
            nn.BatchNorm2d(c2) if batch_norm else nn.Identity(),
            act_cls(),
            pool_cls(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c2 * 5 * 5, 120),
            nn.BatchNorm1d(120) if batch_norm else nn.Identity(),
            act_cls(),
            nn.Linear(120, 84),
            nn.BatchNorm1d(84) if batch_norm else nn.Identity(),
            act_cls(),
            nn.Linear(84, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def init_weights(model, init_method="he_uniform", init_std=0.01, activation="relu"):
    if init_method == "default":
        return
    nonlinearity = "relu" if activation == "relu" else "sigmoid"
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            if init_method == "gaussian":
                nn.init.normal_(m.weight, mean=0.0, std=init_std)
            elif init_method == "xavier_uniform":
                nn.init.xavier_uniform_(m.weight)
            elif init_method == "xavier_normal":
                nn.init.xavier_normal_(m.weight)
            elif init_method == "he_uniform":
                nn.init.kaiming_uniform_(m.weight, nonlinearity=nonlinearity)
            elif init_method == "he_normal":
                nn.init.kaiming_normal_(m.weight, nonlinearity=nonlinearity)
            else:
                raise ValueError(f"未知初始化方式：{init_method}")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            if m.weight is not None:
                nn.init.ones_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


def split_decay_params(model):
    """权重衰减仅作用于卷积/全连接权重，不作用于偏置与 BN 仿射参数。"""
    decay, no_decay = [], []
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            decay.append(m.weight)
            if m.bias is not None:
                no_decay.append(m.bias)
        elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            for p in (m.weight, m.bias):
                if p is not None:
                    no_decay.append(p)
    seen = {id(p) for p in decay + no_decay}
    no_decay.extend(p for p in model.parameters() if p.requires_grad and id(p) not in seen)
    return decay, no_decay


@torch.no_grad()
def compute_weight_l2_norm(decay_params):
    if not decay_params:
        return 0.0
    total_sq = sum(p.detach().float().square().sum() for p in decay_params)
    return float(total_sq.sqrt().item())


def build_model(config):
    if config.get("model", "lenet") != "lenet":
        raise ValueError(f"未知模型：{config.get('model')}")
    model = LeNet(
        activation=config["activation"],
        batch_norm=config["batch_norm"],
        first_kernel_size=config["first_kernel_size"],
        channels=config["channels"],
        pooling=config["pooling"],
    )
    init_weights(model, config.get("init", "he_uniform"),
                 config.get("init_std", 0.01), config["activation"])
    return model
