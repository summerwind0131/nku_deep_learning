"""实验四训练参数。"""
import argparse
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="lab04 字符级 LSTM 文本生成")
    runtime = parser.add_argument_group("运行设置")
    runtime.add_argument("--name", default="lstm_s42")
    runtime.add_argument("--data-dir", default=str(BASE_DIR / "data"))
    runtime.add_argument("--output-dir", default=str(BASE_DIR / "results"))
    runtime.add_argument("--device", choices=["auto", "cuda", "cpu", "mps"], default="auto")
    runtime.add_argument("--resume", help="从已有实验的 last.pth 续训")

    model = parser.add_argument_group("模型设置")
    model.add_argument("--embed-dim", type=int, default=64)
    model.add_argument("--hidden-size", type=int, default=256)
    model.add_argument("--num-layers", type=int, default=1)

    training = parser.add_argument_group("训练设置")
    training.add_argument("--epochs", type=int, help="训练总轮数，新训练默认 100，续训沿用检查点")
    training.add_argument("--batch-size", type=int, default=32)
    training.add_argument("--seq-len", type=int, default=64, help="截断反向传播的序列长度")
    training.add_argument("--lr", type=float, default=0.001)
    training.add_argument("--clip", type=float, default=1.0, help="梯度裁剪的最大范数")
    training.add_argument("--seed", type=int, default=42)

    args = parser.parse_args(argv)
    if args.epochs is None and not args.resume:
        args.epochs = 100
    if args.epochs is not None and args.epochs <= 0:
        parser.error("epochs 必须大于 0")
    if min(args.batch_size, args.seq_len, args.lr, args.clip) <= 0:
        parser.error("batch-size、seq-len、lr 和 clip 必须大于 0")
    return args
