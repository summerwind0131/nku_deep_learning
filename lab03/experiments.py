"""实验三计划定义：run_experiments.py 与 plot.py 共用这里的配置。

统一基线：无 BN 的 ReLU + AvgPool LeNet，默认 40 轮、批大小 64、朴素 SGD (lr=0.05)。
其余设置由 config.py 统一提供，各实验只写相对基线变化的参数；跨组复用基线不重复训练。
"""
from .config import parse_args

EXPERIMENTS = {
    # 必做 1A：参数初始化对比（朴素 SGD, bs=64, lr=0.05）
    "init_gaussian_001": {
        "label": "高斯初始化 (σ=0.01)",
        "args": ["--init", "gaussian", "--init-std", "0.01"],
    },
    "init_gaussian_01": {
        "label": "高斯初始化 (σ=0.1)",
        "args": ["--init", "gaussian", "--init-std", "0.1"],
    },
    "init_xavier": {
        "label": "Xavier 均匀初始化",
        "args": ["--init", "xavier_uniform"],
    },
    "init_he": {
        "label": "He 初始化（SGD 基线）",
        "args": ["--init", "he_uniform"],
    },

    # 必做 1B：批量大小对比（s=64 复用 init_he）
    "bs_1": {
        "label": "s = 1（纯随机梯度）",
        "args": ["--batch-size", "1", "--epochs", "10"],
    },
    "bs_16": {
        "label": "s = 16",
        "args": ["--batch-size", "16"],
    },
    "bs_256": {
        "label": "s = 256",
        "args": ["--batch-size", "256"],
    },
    "bs_1024": {
        "label": "s = 1024",
        "args": ["--batch-size", "1024"],
    },
    "bs_50000": {
        "label": "s = 50000（全批量）",
        "args": ["--batch-size", "50000", "--micro-batch-size", "5000"],
    },

    # 必做 1C：学习率策略（11.11.3 节，固定学习率复用 init_he）
    "sched_exp": {
        "label": "指数衰减 (γ=0.90)",
        "args": ["--scheduler", "exponential", "--lr-gamma", "0.90"],
    },
    "sched_piecewise": {
        "label": "分段学习率 ([20,30], ×0.2)",
        "args": ["--scheduler", "piecewise", "--lr-milestones", "20", "30", "--lr-decay-factor", "0.2"],
    },
    "sched_poly": {
        "label": "多项式衰减 (α=2.0)",
        "args": ["--scheduler", "polynomial", "--lr-power", "2.0"],
    },
    "sched_linear": {
        "label": "线性衰减",
        "args": ["--scheduler", "linear"],
    },
    "sched_cosine": {
        "label": "余弦衰减",
        "args": ["--scheduler", "cosine"],
    },
    "sched_warmup": {
        "label": "预热 + 固定 (5 轮)",
        "args": ["--scheduler", "warmup", "--warmup-epochs", "5"],
    },
    "sched_warmup_cosine": {
        "label": "预热 + 余弦衰减 (SGD)",
        "args": ["--scheduler", "warmup_cosine", "--warmup-epochs", "5"],
    },

    # 必做 2：Adam（He 初始化 + 预热余弦衰减）
    "adam_lr1e3": {
        "label": "Adam (lr=1e-3)",
        "args": ["--optimizer", "adam", "--lr", "0.001", "--scheduler", "warmup_cosine", "--warmup-epochs", "5"],
    },
    "adam_lr5e4": {
        "label": "Adam (lr=5e-4)",
        "args": ["--optimizer", "adam", "--lr", "0.0005", "--scheduler", "warmup_cosine", "--warmup-epochs", "5"],
    },

    # 附加题 1：SGD + 动量法、权重衰减与 Nesterov（He + 预热余弦衰减）
    "sgd_mom09": {
        "label": "SGD + 动量 (β=0.9)",
        "args": ["--momentum", "0.9", "--scheduler", "warmup_cosine", "--warmup-epochs", "5"],
    },
    "sgd_mom09_nesterov": {
        "label": "SGD + 动量 + Nesterov",
        "args": ["--momentum", "0.9", "--nesterov", "--scheduler", "warmup_cosine", "--warmup-epochs", "5"],
    },
    "sgd_mom09_wd1e4": {
        "label": "SGD+动量 (wd=1e-4)",
        "args": ["--momentum", "0.9", "--weight-decay", "1e-4", "--scheduler", "warmup_cosine", "--warmup-epochs", "5"],
    },
    "sgd_mom09_wd1e3": {
        "label": "SGD+动量 (wd=1e-3)",
        "args": ["--momentum", "0.9", "--weight-decay", "1e-3", "--scheduler", "warmup_cosine", "--warmup-epochs", "5"],
    },
    "sgd_mom09_wd1e2": {
        "label": "SGD+动量 (wd=1e-2)",
        "args": ["--momentum", "0.9", "--weight-decay", "1e-2", "--scheduler", "warmup_cosine", "--warmup-epochs", "5"],
    },

    # 附加题 2：AdamW vs Adam（He + 预热余弦衰减）
    "adam_wd1e4": {
        "label": "Adam (wd=1e-4)",
        "args": ["--optimizer", "adam", "--lr", "0.001", "--weight-decay", "1e-4", "--scheduler", "warmup_cosine"],
    },
    "adam_wd1e2": {
        "label": "Adam (wd=1e-2)",
        "args": ["--optimizer", "adam", "--lr", "0.001", "--weight-decay", "1e-2", "--scheduler", "warmup_cosine"],
    },
    "adam_wd5e2": {
        "label": "Adam (wd=5e-2)",
        "args": ["--optimizer", "adam", "--lr", "0.001", "--weight-decay", "5e-2", "--scheduler", "warmup_cosine"],
    },
    "adamw_wd1e4": {
        "label": "AdamW (wd=1e-4)",
        "args": ["--optimizer", "adamw", "--lr", "0.001", "--weight-decay", "1e-4", "--scheduler", "warmup_cosine"],
    },
    "adamw_wd1e2": {
        "label": "AdamW (wd=1e-2)",
        "args": ["--optimizer", "adamw", "--lr", "0.001", "--weight-decay", "1e-2", "--scheduler", "warmup_cosine"],
    },
    "adamw_wd5e2": {
        "label": "AdamW (wd=5e-2)",
        "args": ["--optimizer", "adamw", "--lr", "0.001", "--weight-decay", "5e-2", "--scheduler", "warmup_cosine"],
    },
}

GROUPS = {
    "init": ("参数初始化对比（朴素 SGD, bs=64, lr=0.05）", "必做 1A",
             ["init_gaussian_001", "init_gaussian_01", "init_xavier", "init_he"]),
    "batch_size": ("批量大小对比（朴素 SGD + He, lr=0.05）", "必做 1B",
                   ["bs_1", "bs_16", "init_he", "bs_256", "bs_1024", "bs_50000"]),
    "scheduler": ("学习率调度策略对比（朴素 SGD + He, bs=64, lr=0.05）", "必做 1C",
                  ["init_he", "sched_exp", "sched_piecewise", "sched_poly",
                   "sched_linear", "sched_cosine", "sched_warmup", "sched_warmup_cosine"]),
    "adam": ("Adam 与朴素 SGD 对比（He + 预热余弦衰减）", "必做 2",
             ["sched_warmup_cosine", "adam_lr1e3", "adam_lr5e4"]),
    "momentum_nesterov": ("SGD + 动量法与 Nesterov 加速（He + 预热余弦衰减）", "附加题 1A/1C",
                          ["sched_warmup_cosine", "sgd_mom09", "sgd_mom09_nesterov"]),
    "sgd_wd": ("SGD + 动量法权重衰减率对比（β=0.9, 预热余弦衰减）", "附加题 1B",
               ["sgd_mom09", "sgd_mom09_wd1e4", "sgd_mom09_wd1e3", "sgd_mom09_wd1e2"]),
    "adam_vs_adamw": ("Adam 与 AdamW 权重衰减对比（lr=1e-3, 预热余弦衰减）", "附加题 2",
                      ["adam_lr1e3", "adam_wd1e4", "adamw_wd1e4",
                       "adam_wd1e2", "adamw_wd1e2", "adam_wd5e2", "adamw_wd5e2"]),
}

CURVE_RUNS = ["init_he", "sched_warmup_cosine", "adam_lr1e3", "sgd_mom09_nesterov", "adamw_wd1e2"]
BONUS_ONLY = [
    "sgd_mom09", "sgd_mom09_nesterov",
    "sgd_mom09_wd1e4", "sgd_mom09_wd1e3", "sgd_mom09_wd1e2",
    "adam_wd1e4", "adam_wd1e2", "adam_wd5e2",
    "adamw_wd1e4", "adamw_wd1e2", "adamw_wd5e2",
]
MAIN_EXPERIMENTS = [name for name in EXPERIMENTS if name not in BONUS_ONLY]


def run_name(experiment, seed):
    return f"{experiment}_s{seed}"


def resolve_config(experiment, extra_args=None):
    """通过 config.parse_args 解析实验完整参数，避免在多处重复写默认值。"""
    return vars(parse_args([*EXPERIMENTS[experiment]["args"], *(extra_args or [])]))
