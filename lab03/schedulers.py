"""第 11.11.3 节学习率调度器实现。"""
import math
import torch

SCHEDULER_CHOICES = [
    "constant", "exponential", "piecewise", "polynomial",
    "linear", "cosine", "warmup", "warmup_cosine",
]


def compute_lr_factor(scheduler_name, epoch_idx, config):
    """计算第 epoch_idx 轮（0-based）的学习率缩放倍数 η_t / η_0。"""
    epochs = int(config["epochs"])
    base_lr = float(config["lr"])
    min_ratio = min(1.0, float(config.get("min_lr", 1e-4)) / base_lr)

    if scheduler_name in ("constant", "none"):
        return 1.0
    if scheduler_name == "exponential":
        return max(min_ratio, float(config.get("lr_gamma", 0.90)) ** epoch_idx)
    if scheduler_name == "piecewise":
        milestones = config.get("lr_milestones", [20, 30])
        decay = float(config.get("lr_decay_factor", 0.2))
        return max(min_ratio, decay ** sum(1 for m in milestones if epoch_idx >= m))
    if scheduler_name in ("linear", "polynomial"):
        if epochs <= 1:
            return 1.0
        power = 1.0 if scheduler_name == "linear" else float(config.get("lr_power", 2.0))
        progress = min(1.0, max(0.0, epoch_idx / (epochs - 1)))
        return min_ratio + (1.0 - min_ratio) * ((1.0 - progress) ** power)
    if scheduler_name == "cosine":
        if epochs <= 1:
            return 1.0
        progress = min(1.0, max(0.0, epoch_idx / (epochs - 1)))
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))
    if scheduler_name in ("warmup", "warmup_cosine"):
        w = max(1, min(int(config.get("warmup_epochs", 5)), epochs))
        if epoch_idx < w:
            return (epoch_idx + 1) / w
        if scheduler_name == "warmup" or epochs <= w:
            return 1.0
        progress = min(1.0, max(0.0, (epoch_idx - (w - 1)) / (epochs - w)))
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))

    raise ValueError(f"未知学习率调度策略：{scheduler_name}")


def compute_lr_schedule(config):
    """返回长度等于 epochs 的逐轮理论学习率列表。"""
    base_lr = float(config["lr"])
    name = config["scheduler"]
    return [base_lr * compute_lr_factor(name, i, config) for i in range(int(config["epochs"]))]


def build_scheduler(optimizer, config):
    """构建按 epoch 更新的 LambdaLR；固定学习率返回 None。"""
    name = config["scheduler"]
    if name in ("constant", "none"):
        return None
    snapshot = dict(config)
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda epoch_idx: compute_lr_factor(name, epoch_idx, snapshot)
    )
