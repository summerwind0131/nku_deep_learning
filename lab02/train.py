import csv
import json
import random
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .config import parse_args
from .data import get_data_loader
from .engine import evaluate, train_one_epoch
from .models import build_model


# 写入检查点、续训时恢复的训练配置；其余参数（数据位置、设备、加载进程数）属于运行环境。
TRAIN_KEYS = [
    "dataset",
    "model",
    "split_seed",
    "activation",
    "batch_norm",
    "first_kernel_size",
    "channels",
    "pooling",
    "epochs",
    "batch_size",
    "seed",
    "optimizer",
    "lr",
    "momentum",
    "weight_decay",
    "scheduler",
    "precision",
]

HISTORY_FIELDS = [
    "epoch",
    "lr",
    "train_loss",
    "train_total_loss",
    "train_error",
    "val_loss",
    "val_error",
    "test_loss",
    "test_error",
    "epoch_seconds",
]


def resolve_device(name):
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("当前环境没有可用的 CUDA")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("当前环境没有可用的 MPS")
    return torch.device(name)


def check_precision(precision, device):
    if precision == "fp32":
        return
    if device.type != "cuda":
        raise RuntimeError(f"{precision} 混合精度需要 CUDA；CPU/MPS 调试请使用 fp32")
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("当前 GPU 不支持 BF16，请改用 fp16 或 fp32")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng_state(train_loader):
    """保存随机状态；NumPy 的数组转换为列表以兼容 weights_only=True。"""
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (
            numpy_state[0],
            numpy_state[1].tolist(),
            int(numpy_state[2]),
            int(numpy_state[3]),
            float(numpy_state[4]),
        ),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "train_generator": train_loader.generator.get_state(),
    }


def restore_rng_state(state, train_loader):
    random.setstate(state["python"])
    numpy_state = state["numpy"]
    np.random.set_state((
        numpy_state[0],
        np.asarray(numpy_state[1], dtype=np.uint32),
        numpy_state[2],
        numpy_state[3],
        numpy_state[4],
    ))
    torch.set_rng_state(state["torch"].cpu())
    train_loader.generator.set_state(state["train_generator"].cpu())
    if state["cuda"] and torch.cuda.is_available():
        if len(state["cuda"]) != torch.cuda.device_count():
            warnings.warn("GPU 数量与检查点不一致，无法精确恢复 CUDA 随机状态")
        else:
            torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def build_optimizer(model, config):
    # weight_decay 作为显式 L2 项加在 engine 的 total_loss 中（只作用于全连接层权重），
    # 因此优化器本身不再重复设置 weight_decay。
    if config["optimizer"] == "adam":
        return torch.optim.Adam(model.parameters(), lr=config["lr"])
    return torch.optim.SGD(
        model.parameters(), lr=config["lr"], momentum=config["momentum"]
    )


def build_scheduler(optimizer, config):
    if config["scheduler"] == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config["epochs"]
        )
    return None


def atomic_save(obj, path):
    temp_path = path.with_suffix(".tmp")
    torch.save(obj, temp_path)
    temp_path.replace(path)


def write_json(obj, path):
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def save_history(history, path):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        writer.writerows(history)


def runtime_info(config, args, run_dir, device, num_workers):
    info = dict(config)
    info.update({
        "data_dir": str(Path(args.data_dir).resolve()),
        "output_dir": str(run_dir),
        "device": device.type,
        "num_workers": num_workers,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    })
    return info


def write_summary(model, run_dir, test_loader, criterion, device, config, num_params):
    """重新加载 best.pth 并在测试集上评估，同时校验保存的权重可用。"""
    best = torch.load(run_dir / "best.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(best["model_state_dict"])
    test_loss, test_error = evaluate(
        model, test_loader, criterion, device, config["precision"]
    )
    summary = {
        "num_params": num_params,
        "precision": config["precision"],
        "best_epoch": best["epoch"],
        "best_val_error": best["val_error"],
        "best_model_test_loss": test_loss,
        "best_model_test_error": test_error,
    }
    write_json(summary, run_dir / "summary.json")
    return summary


def main():
    args = parse_args()
    device = resolve_device(args.device)
    checkpoint = None

    if args.resume:
        checkpoint_path = Path(args.resume).resolve()
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        run_dir = checkpoint_path.parent
        start_epoch = checkpoint["completed_epochs"]
        if args.epochs is not None:
            if args.epochs < start_epoch:
                raise ValueError(f"--epochs 是总轮数，不能小于已完成的 {start_epoch} 轮")
            config["epochs"] = args.epochs
        history = checkpoint["history"]
        best_val_error = checkpoint["best_val_error"]
        best_epoch = checkpoint["best_epoch"]
        print(
            f"从 {checkpoint_path} 续训：已完成 {start_epoch}/{config['epochs']} 轮；"
            "其余训练配置以检查点为准"
        )
    else:
        if (
            not args.name
            or args.name in {".", ".."}
            or any(c in args.name for c in '<>:"/\\|?*')
        ):
            raise ValueError("请使用简单的实验名，例如 lenet_baseline")
        config = {key: getattr(args, key) for key in TRAIN_KEYS}
        config["name"] = args.name
        # 先检查精度与设备，避免配置无效时留下空的结果目录。
        check_precision(config["precision"], device)
        run_dir = (Path(args.output_dir) / args.name).resolve()
        if run_dir.exists():
            raise FileExistsError(
                f"{run_dir} 已存在，请换一个 --name，或者使用 --resume 继续训练"
            )
        run_dir.mkdir(parents=True)
        start_epoch = 0
        history = []
        best_val_error = float("inf")
        best_epoch = 0

    check_precision(config["precision"], device)
    set_seed(config["seed"])

    model = build_model(config).to(device)
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)
    scaler = torch.amp.GradScaler("cuda", enabled=config["precision"] == "fp16")
    criterion = nn.CrossEntropyLoss()

    pin_memory = device.type == "cuda"
    train_loader, val_loader, test_loader = get_data_loader(
        data_dir=args.data_dir,
        batch_size=config["batch_size"],
        split_seed=config["split_seed"],
        train_seed=config["seed"],
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    # 训练误差用不打乱的独立加载器计算，避免消耗训练加载器的随机状态。
    train_eval_loader = DataLoader(
        train_loader.dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if scheduler is not None:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
        rng_state = checkpoint["rng_state"]
    else:
        rng_state = capture_rng_state(train_loader)

    num_params = sum(p.numel() for p in model.parameters())
    write_json(
        runtime_info(config, args, run_dir, device, args.num_workers),
        run_dir / "config.json",
    )
    print(
        f"设备：{device}，精度：{config['precision']}，"
        f"加载进程：{args.num_workers}，参数量：{num_params:,}"
    )

    # 模型和数据初始化完成后再恢复随机状态，保证续训与连续训练对齐。
    restore_rng_state(rng_state, train_loader)

    if start_epoch < config["epochs"]:
        (run_dir / "summary.json").unlink(missing_ok=True)

    for epoch in range(start_epoch, config["epochs"]):
        start_time = time.perf_counter()
        lr = optimizer.param_groups[0]["lr"]

        train_loss, train_total_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            l2=config["weight_decay"],
            precision=config["precision"],
            scaler=scaler,
        )
        if scheduler is not None:
            scheduler.step()

        _, train_error = evaluate(
            model, train_eval_loader, criterion, device, config["precision"]
        )
        val_loss, val_error = evaluate(
            model, val_loader, criterion, device, config["precision"]
        )
        test_loss, test_error = evaluate(
            model, test_loader, criterion, device, config["precision"]
        )
        epoch_seconds = time.perf_counter() - start_time

        record = {
            "epoch": epoch + 1,
            "lr": lr,
            "train_loss": train_loss,
            "train_total_loss": train_total_loss,
            "train_error": train_error,
            "val_loss": val_loss,
            "val_error": val_error,
            "test_loss": test_loss,
            "test_error": test_error,
            "epoch_seconds": epoch_seconds,
        }
        history.append(record)

        # 只按验证误差选模；误差相同时保留较早轮次。
        is_best = val_error < best_val_error
        if is_best:
            best_val_error = val_error
            best_epoch = epoch + 1
            atomic_save({
                "config": config,
                "epoch": epoch + 1,
                "val_error": val_error,
                "model_state_dict": model.state_dict(),
            }, run_dir / "best.pth")

        atomic_save({
            "config": config,
            "completed_epochs": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": (
                scheduler.state_dict() if scheduler is not None else None
            ),
            "scaler_state_dict": scaler.state_dict(),
            "rng_state": capture_rng_state(train_loader),
            "history": history,
            "best_val_error": best_val_error,
            "best_epoch": best_epoch,
        }, run_dir / "last.pth")
        save_history(history, run_dir / "history.csv")

        print(
            f"Epoch {epoch + 1}/{config['epochs']} | "
            f"loss={train_loss:.4f} | "
            f"train_err={train_error:.2%} | "
            f"val_err={val_error:.2%} | "
            f"test_err={test_error:.2%} | "
            f"{epoch_seconds:.1f}s" + (" *" if is_best else "")
        )

    if best_epoch == 0:
        print("没有已完成的训练轮次，未生成 summary.json")
        return

    summary = write_summary(
        model, run_dir, test_loader, criterion, device, config, num_params
    )
    print(
        f"最佳轮次 {summary['best_epoch']}：val_err={summary['best_val_error']:.2%}，"
        f"test_err={summary['best_model_test_error']:.2%}"
    )


if __name__ == "__main__":
    main()
