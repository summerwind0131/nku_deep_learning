from .lenet import LeNet


def build_model(config):
    return LeNet(
        activation=config["activation"],
        batch_norm=config["batch_norm"],
        first_kernel_size=config["first_kernel_size"],
        channels=config["channels"],
        pooling=config["pooling"],
    )
