"""实验三单组训练入口：支持检查点保存、随机状态精确恢复与续训。"""
import csv
import json
import math
import random
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .config import parse_args
from .data import get_data_loaders
from .engine import evaluate, sync_device, train_one_epoch
from .models import build_model, compute_weight_l2_norm, split_decay_params
from .schedulers import build_scheduler

TRAIN_KEYS = [
    "dataset", "model", "split_seed", "activation", "batch_norm",
    "first_kernel_size", "channels", "pooling", "init", "init_std",
    "epochs", "batch_size", "micro_batch_size", "seed",
    "optimizer", "lr", "momentum", "nesterov", "weight_decay",
    "scheduler", "min_lr", "lr_gamma", "lr_milestones",
    "lr_decay_factor", "lr_power", "warmup_epochs", "precision",
]

HISTORY_FIELDS = [
    "epoch", "lr", "train_loss", "train_error", "val_loss", "val_error",
    "test_loss", "test_error", "weight_l2_norm",
    "train_seconds", "cum_train_seconds", "epoch_seconds",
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
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (
            numpy_state[0], numpy_state[1].tolist(),
            int(numpy_state[2]), int(numpy_state[3]), float(numpy_state[4]),
        ),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "train_generator": train_loader.generator.get_state(),
    }


def restore_rng_state(state, train_loader):
    random.setstate(state["python"])
    ns = state["numpy"]
    np.random.set_state((ns[0], np.asarray(ns[1], dtype=np.uint32), ns[2], ns[3], ns[4]))
    torch.set_rng_state(state["torch"].cpu())
    train_loader.generator.set_state(state["train_generator"].cpu())
    if state["cuda"] and torch.cuda.is_available():
        if len(state["cuda"]) != torch.cuda.device_count():
            warnings.warn("GPU 数量与检查点不一致，无法精确恢复 CUDA 随机状态")
        else:
            torch.cuda.set_rng_state_all([v.cpu() for v in state["cuda"]])


def build_optimizer(model, config):
    """按参数组构建优化器：权重衰减仅作用于卷积与全连接权重。"""
    decay, no_decay = split_decay_params(model)
    groups = [{"params": decay, "weight_decay": config["weight_decay"]}]
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})

    opt = config["optimizer"]
    if opt == "sgd":
        return torch.optim.SGD(groups, lr=config["lr"], momentum=config["momentum"],
                               nesterov=config["nesterov"])
    if opt == "adam":
        return torch.optim.Adam(groups, lr=config["lr"])
    if opt == "adamw":
        return torch.optim.AdamW(groups, lr=config["lr"])
    raise ValueError(f"未知优化器：{opt}")


def atomic_save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def write_json(obj, path):
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def save_history(history, path):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        writer.writerows(history)


def runtime_info(config, args, run_dir, device):
    info = dict(config)
    info.update({
        "data_dir": str(Path(args.data_dir).resolve()),
        "output_dir": str(run_dir),
        "device": device.type,
        "num_workers": args.num_workers,
        "preload": args.preload,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    })
    return info


def write_summary(model, run_dir, test_loader, criterion, device, config,
                  num_params, history, init_weight_l2_norm):
    best = torch.load(run_dir / "best.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(best["model_state_dict"])
    test_loss, test_error = evaluate(model, test_loader, criterion, device, config["precision"])
    last = history[-1]
    summary = {
        "num_params": num_params,
        "precision": config["precision"],
        "init_weight_l2_norm": init_weight_l2_norm,
        "best_epoch": best["epoch"],
        "best_val_error": best["val_error"],
        "best_model_test_loss": test_loss,
        "best_model_test_error": test_error,
        "final_epoch": int(last["epoch"]),
        "final_train_loss": float(last["train_loss"]),
        "final_train_error": float(last["train_error"]),
        "final_val_error": float(last["val_error"]),
        "final_test_error": float(last["test_error"]),
        "final_weight_l2_norm": float(last["weight_l2_norm"]),
        "total_train_seconds": float(last["cum_train_seconds"]),
    }
    write_json(summary, run_dir / "summary.json")
    return summary


def main(argv=None):
    args = parse_args(argv)
    device = resolve_device(args.device)
    checkpoint = None

    if args.resume:
        ckpt_path = Path(args.resume).resolve()
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        run_dir = ckpt_path.parent
        start_epoch = checkpoint["completed_epochs"]
        if args.epochs is not None:
            if args.epochs < start_epoch:
                raise ValueError(f"--epochs 是总轮数，不能小于已完成的 {start_epoch} 轮")
            config["epochs"] = args.epochs
        history = checkpoint["history"]
        best_val_error = checkpoint["best_val_error"]
        best_epoch = checkpoint["best_epoch"]
        init_weight_l2_norm = checkpoint.get("init_weight_l2_norm", 0.0)
        cum_train_seconds = float(history[-1]["cum_train_seconds"]) if history else 0.0
        print(f"从 {ckpt_path} 续训：已完成 {start_epoch}/{config['epochs']} 轮")
    else:
        if not args.name or args.name in {".", ".."} or any(c in args.name for c in '<>:"/\\|?*'):
            raise ValueError("请使用简单的实验名，例如 sgd_he")
        config = {key: getattr(args, key) for key in TRAIN_KEYS}
        config["name"] = args.name
        check_precision(config["precision"], device)
        run_dir = (Path(args.output_dir) / args.name).resolve()
        if run_dir.exists():
            raise FileExistsError(f"{run_dir} 已存在，请换一个 --name 或使用 --resume")
        run_dir.mkdir(parents=True)
        start_epoch, history, best_val_error, best_epoch = 0, [], float("inf"), 0
        init_weight_l2_norm, cum_train_seconds = None, 0.0

    check_precision(config["precision"], device)
    set_seed(config["seed"])

    model = build_model(config).to(device)
    decay_params, _ = split_decay_params(model)
    if init_weight_l2_norm is None:
        init_weight_l2_norm = compute_weight_l2_norm(decay_params)

    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)
    scaler = torch.amp.GradScaler("cuda", enabled=config["precision"] == "fp16")
    criterion = nn.CrossEntropyLoss()

    train_loader, train_eval_loader, val_loader, test_loader = get_data_loaders(
        data_dir=args.data_dir, batch_size=config["batch_size"],
        split_seed=config["split_seed"], train_seed=config["seed"],
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
        preload=args.preload, device=device,
    )

    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if scheduler is not None and checkpoint["scheduler_state_dict"] is not None:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
        rng_state = checkpoint["rng_state"]
    else:
        rng_state = capture_rng_state(train_loader)

    num_params = sum(p.numel() for p in model.parameters())
    write_json(runtime_info(config, args, run_dir, device), run_dir / "config.json")
    print(f"[{config['name']}] 设备：{device} | 优化器：{config['optimizer']} | "
          f"初始化：{config['init']} | bs={config['batch_size']} | "
          f"lr={config['lr']} | 调度：{config['scheduler']} | 参数量：{num_params:,}")

    restore_rng_state(rng_state, train_loader)
    if start_epoch < config["epochs"]:
        (run_dir / "summary.json").unlink(missing_ok=True)

    for epoch in range(start_epoch, config["epochs"]):
        sync_device(device)
        epoch_start = time.perf_counter()
        lr = float(optimizer.param_groups[0]["lr"])

        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            precision=config["precision"], scaler=scaler,
            micro_batch_size=config["micro_batch_size"],
        )
        sync_device(device)
        train_seconds = time.perf_counter() - epoch_start
        cum_train_seconds += train_seconds

        if scheduler is not None:
            scheduler.step()

        _, train_error = evaluate(model, train_eval_loader, criterion, device, config["precision"])
        val_loss, val_error = evaluate(model, val_loader, criterion, device, config["precision"])
        test_loss, test_error = evaluate(model, test_loader, criterion, device, config["precision"])
        sync_device(device)
        epoch_seconds = time.perf_counter() - epoch_start
        weight_l2_norm = compute_weight_l2_norm(decay_params)

        if not math.isfinite(train_loss):
            warnings.warn(f"Epoch {epoch + 1} 出现非有限训练损失：{train_loss}")

        history.append({
            "epoch": epoch + 1, "lr": lr, "train_loss": train_loss,
            "train_error": train_error, "val_loss": val_loss, "val_error": val_error,
            "test_loss": test_loss, "test_error": test_error,
            "weight_l2_norm": weight_l2_norm,
            "train_seconds": train_seconds, "cum_train_seconds": cum_train_seconds,
            "epoch_seconds": epoch_seconds,
        })

        is_best = val_error < best_val_error
        if is_best:
            best_val_error = val_error
            best_epoch = epoch + 1
            atomic_save({
                "config": config, "epoch": epoch + 1, "val_error": val_error,
                "model_state_dict": model.state_dict(),
            }, run_dir / "best.pth")

        atomic_save({
            "config": config, "completed_epochs": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state_dict": scaler.state_dict(),
            "rng_state": capture_rng_state(train_loader),
            "history": history, "best_val_error": best_val_error,
            "best_epoch": best_epoch, "init_weight_l2_norm": init_weight_l2_norm,
        }, run_dir / "last.pth")
        save_history(history, run_dir / "history.csv")

        print(f"Epoch {epoch + 1}/{config['epochs']} | lr={lr:.5f} | loss={train_loss:.4f} | "
              f"train_err={train_error:.2%} | val_err={val_error:.2%} | "
              f"test_err={test_error:.2%} | ||W||={weight_l2_norm:.2f} | "
              f"train={train_seconds:.2f}s" + (" *" if is_best else ""))

    if best_epoch == 0:
        print("没有已完成的训练轮次，未生成 summary.json")
        return

    summary = write_summary(
        model, run_dir, test_loader, criterion, device, config,
        num_params, history, init_weight_l2_norm,
    )
    print(f"最佳轮次 {summary['best_epoch']}：val_err={summary['best_val_error']:.2%}，"
          f"test_err={summary['best_model_test_error']:.2%}，"
          f"累计训练 {summary['total_train_seconds']:.1f}s")


if __name__ == "__main__":
    main()
