import argparse
from pathlib import Path

def parse_args():
    base_dir=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser(description="lab02实验")

    runtime=parser.add_argument_group("运行设置")
    runtime.add_argument("--name",default="lenet_baseline")
    runtime.add_argument(
        "--data-dir",
        default=str(base_dir/"data"),
    )
    runtime.add_argument(
        "--output-dir",
        default=str(base_dir/"results")
    )
    runtime.add_argument(
        "--device",
        choices=["auto","cuda","cpu","mps"],
        default="auto"
    )
    runtime.add_argument(
        "--resume",default=None
    )
    runtime.add_argument("--num-workers",type=int,default=0,
                         help="数据加载进程数；0 表示在主进程中加载")


    task=parser.add_argument_group("数据与模型")
    task.add_argument(
        "--dataset",
        choices=["fashion_mnist"],
        default="fashion_mnist"
    )
    task.add_argument(
        "--model",
        choices=["lenet", "vgg", "nin", "googlenet", "resnet"],
        default="lenet"
    )
    task.add_argument("--split-seed",type=int,default=42)
    task.add_argument(
        "--activation",
        choices=["sigmoid","relu"],
        default="sigmoid"
    )
    task.add_argument("--batch-norm",action="store_true")
    task.add_argument(
        "--first-kernel-size",
        type=int,
        choices=[3,5,7],
        default=5,
    )
    task.add_argument(
        "--channels",
        type=int,
        nargs=2,
        default=[6, 16],
    )
    task.add_argument(
        "--pooling",
        choices=["avg", "max"],
        default="avg",
    )

    training = parser.add_argument_group("训练设置")
    training.add_argument(
        "--epochs", type=int, default=None,
        help="训练总轮数；新训练默认 20，续训默认沿用检查点，显式指定可延长训练",
    )
    training.add_argument("--batch-size", type=int, default=64)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument(
        "--optimizer",
        choices=["adam", "sgd"],
        default="adam",
    )
    training.add_argument("--lr", type=float, default=0.001)
    training.add_argument("--momentum", type=float, default=0.9)
    training.add_argument(
        "--weight-decay",
        type=float,
        default=0.0,
    )
    training.add_argument(
        "--scheduler",
        choices=["none", "cosine"],
        default="none",
    )
    training.add_argument(
        "--precision",
        choices=["fp32", "bf16", "fp16"],
        default="fp32",
    )

    args = parser.parse_args()

    if args.epochs is None and not args.resume:
        args.epochs = 20

    if (
        (args.epochs is not None and args.epochs <= 0)
        or args.batch_size <= 0 or args.lr <= 0
    ):
        parser.error("epochs、batch-size 和 lr 必须大于 0")

    if any(channel <= 0 for channel in args.channels):
        parser.error("channels 必须为两个正整数")

    if (
        args.num_workers < 0
        or args.weight_decay < 0
        or args.momentum < 0
    ):
        parser.error(
            "num-workers、weight-decay 和 momentum 不能小于 0"
        )

    if args.model != "lenet":
        # 激活、首层卷积核、通道数和池化方式只对 LeNet 生效，其他模型采用固定结构。
        lenet_only = ["activation", "first_kernel_size", "channels", "pooling"]
        changed = [
            name for name in lenet_only
            if getattr(args, name) != parser.get_default(name)
        ]
        if changed:
            options = "、".join(
                "--" + name.replace("_", "-") for name in changed
            )
            parser.error(f"{options} 只适用于 --model lenet")
        # 其他模型统一使用 ReLU；记录真实结构，避免配置文件里出现默认的 sigmoid。
        args.activation = "relu"
        if args.model == "resnet":
            # BatchNorm 是残差网络结构的一部分，始终启用。
            args.batch_norm = True

    if args.batch_norm and args.batch_size == 1:
        parser.error(
            "启用 BatchNorm 时，训练 batch-size 必须大于 1"
        )

    return args
