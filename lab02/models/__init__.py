from .googlenet import GoogLeNet
from .lenet import LeNet
from .nin import NiN
from .resnet import ResNet
from .vgg import VGG


def build_model(config):
    name = config.get("model", "lenet")
    if name == "lenet":
        return LeNet(
            activation=config["activation"],
            batch_norm=config["batch_norm"],
            first_kernel_size=config["first_kernel_size"],
            channels=config["channels"],
            pooling=config["pooling"],
        )
    if name == "vgg":
        return VGG(batch_norm=config["batch_norm"])
    if name == "nin":
        return NiN(batch_norm=config["batch_norm"])
    if name == "googlenet":
        return GoogLeNet(batch_norm=config["batch_norm"])
    if name == "resnet":
        return ResNet()
    raise ValueError(f"未知模型：{name}")
