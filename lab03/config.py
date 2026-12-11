"""实验三命令行参数解析与校验。"""
import argparse
from pathlib import Path

from .schedulers import SCHEDULER_CHOICES

INIT_CHOICES = [
    "default", "gaussian", "xavier_uniform", "xavier_normal", "he_uniform", "he_normal",
]


def parse_args(argv=None):
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="lab03 优化器实验")

    runtime = parser.add_argument_group("运行设置")
    runtime.add_argument("--name", default="sgd_he")
    runtime.add_argument("--data-dir", default=str(base_dir / "data"))
    runtime.add_argument("--output-dir", default=str(base_dir / "results"))
    runtime.add_argument("--device", choices=["auto", "cuda", "cpu", "mps"], default="auto")
    runtime.add_argument("--resume", default=None)
    runtime.add_argument("--num-workers", type=int, default=0,
                         help="数据加载进程数；0 时默认启用张量预加载")
    runtime.add_argument("--preload", choices=["auto", "device", "cpu", "none"], default="auto",
                         help="张量预加载策略；auto 在 num-workers=0 时将数据常驻训练设备")
    runtime.add_argument("--micro-batch-size", type=int, default=0,
                         help="梯度累积微批大小（>0 且小于 batch-size 时生效）")

    task = parser.add_argument_group("数据与模型")
    task.add_argument("--dataset", choices=["fashion_mnist"], default="fashion_mnist")
    task.add_argument("--model", choices=["lenet"], default="lenet")
    task.add_argument("--split-seed", type=int, default=42)
    task.add_argument("--activation", choices=["relu", "sigmoid"], default="relu")
    task.add_argument("--batch-norm", action="store_true")
    task.add_argument("--first-kernel-size", type=int, choices=[3, 5, 7], default=5)
    task.add_argument("--channels", type=int, nargs=2, default=[6, 16])
    task.add_argument("--pooling", choices=["avg", "max"], default="avg")
    task.add_argument("--init", choices=INIT_CHOICES, default="he_uniform")
    task.add_argument("--init-std", type=float, default=0.01,
                      help="--init gaussian 时使用的正态分布标准差")

    training = parser.add_argument_group("训练设置")
    training.add_argument("--epochs", type=int, default=None,
                          help="训练总轮数；新训练默认 40，续训默认沿用检查点")
    training.add_argument("--batch-size", type=int, default=64)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--optimizer", choices=["sgd", "adam", "adamw"], default="sgd")
    training.add_argument("--lr", type=float, default=0.05)
    training.add_argument("--momentum", type=float, default=0.0)
    training.add_argument("--nesterov", action="store_true")
    training.add_argument("--weight-decay", type=float, default=0.0)
    training.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="fp32")

    sched = parser.add_argument_group("学习率调度")
    sched.add_argument("--scheduler", choices=[*SCHEDULER_CHOICES, "none"], default="constant")
    sched.add_argument("--min-lr", type=float, default=1e-4)
    sched.add_argument("--lr-gamma", type=float, default=0.90)
    sched.add_argument("--lr-milestones", type=int, nargs="+", default=[20, 30])
    sched.add_argument("--lr-decay-factor", type=float, default=0.2)
    sched.add_argument("--lr-power", type=float, default=2.0)
    sched.add_argument("--warmup-epochs", type=int, default=5)

    args = parser.parse_args(argv)
    if args.scheduler == "none":
        args.scheduler = "constant"
    if args.epochs is None and not args.resume:
        args.epochs = 40

    if (
        (args.epochs is not None and args.epochs <= 0)
        or args.batch_size <= 0 or args.lr <= 0 or args.init_std <= 0
    ):
        parser.error("epochs、batch-size、lr 和 init-std 必须大于 0")
    if args.min_lr < 0 or args.min_lr > args.lr:
        parser.error("min-lr 必须满足 0 <= min-lr <= lr")
    if any(ch <= 0 for ch in args.channels):
        parser.error("channels 必须为两个正整数")
    if (
        args.num_workers < 0 or args.weight_decay < 0
        or args.momentum < 0 or args.micro_batch_size < 0
    ):
        parser.error("num-workers、weight-decay、momentum 和 micro-batch-size 不能小于 0")
    if args.warmup_epochs < 1 or args.lr_power <= 0:
        parser.error("warmup-epochs 必须 >= 1，lr-power 必须 > 0")
    if not (0 < args.lr_gamma <= 1) or not (0 < args.lr_decay_factor <= 1):
        parser.error("lr-gamma 和 lr-decay-factor 必须在 (0, 1] 区间内")
    if args.batch_norm and args.batch_size == 1:
        parser.error("启用 BatchNorm 时，训练 batch-size 必须大于 1")
    if args.batch_norm and args.micro_batch_size > 0:
        parser.error("启用 BatchNorm 时不能使用 micro-batch-size 梯度累积")
    if args.nesterov and (args.optimizer != "sgd" or args.momentum <= 0):
        parser.error("启用 --nesterov 要求 --optimizer sgd 且 --momentum > 0")

    return args
