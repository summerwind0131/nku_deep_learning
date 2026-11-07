"""实验计划：run_experiments.py 负责运行，plot.py 负责画图，二者共用这里的定义。

必做 2–6 的对比以 ReLU+BN 的 LeNet（relu_bn）为共同基线；必做 1 的曲线用 sigmoid 基线。
除被对比的因素外，其余设置（优化器、学习率、轮数、批大小、种子）完全一致。
"""

# 每个实验：显示名称 + 传给 lab02.train 的参数（不含 --name/--seed 等公共参数）。
EXPERIMENTS = {
    # 激活函数与 BN（必做 1、2、3）
    "sigmoid": {
        "label": "Sigmoid",
        "args": ["--activation", "sigmoid"],
    },
    "relu": {
        "label": "ReLU",
        "args": ["--activation", "relu"],
    },
    "sigmoid_bn": {
        "label": "Sigmoid+BN",
        "args": ["--activation", "sigmoid", "--batch-norm"],
    },
    "relu_bn": {
        "label": "ReLU+BN（基线）",
        "args": ["--activation", "relu", "--batch-norm"],
    },
    # 第一层卷积核大小（必做 4），5×5 即基线
    "k3": {
        "label": "核 3×3",
        "args": ["--activation", "relu", "--batch-norm", "--first-kernel-size", "3"],
    },
    "k7": {
        "label": "核 7×7",
        "args": ["--activation", "relu", "--batch-norm", "--first-kernel-size", "7"],
    },
    # 输出通道数（必做 5），6/16 即基线
    "c3_8": {
        "label": "通道 3/8",
        "args": ["--activation", "relu", "--batch-norm", "--channels", "3", "8"],
    },
    "c12_32": {
        "label": "通道 12/32",
        "args": ["--activation", "relu", "--batch-norm", "--channels", "12", "32"],
    },
    "c24_64": {
        "label": "通道 24/64",
        "args": ["--activation", "relu", "--batch-norm", "--channels", "24", "64"],
    },
    # 池化方式（必做 6），平均池化即基线
    "maxpool": {
        "label": "最大池化",
        "args": ["--activation", "relu", "--batch-norm", "--pooling", "max"],
    },
    # 附加题：统一加 BN；LeNet 用 relu_bn 作参照
    "vgg_bn": {
        "label": "VGG+BN",
        "args": ["--model", "vgg", "--batch-norm"],
    },
    "nin_bn": {
        "label": "NiN+BN",
        "args": ["--model", "nin", "--batch-norm"],
    },
    "googlenet_bn": {
        "label": "GoogLeNet+BN",
        "args": ["--model", "googlenet", "--batch-norm"],
    },
    "resnet": {
        "label": "ResNet",
        "args": ["--model", "resnet"],
    },
}

# 分组：键为组名，值为 (标题, 对应作业要求, 实验名列表)；列表顺序即图例顺序。
GROUPS = {
    "activation": ("激活函数", "必做 2", ["sigmoid", "relu"]),
    "batchnorm": ("BatchNorm", "必做 3", ["sigmoid", "sigmoid_bn", "relu", "relu_bn"]),
    "kernel": ("第一层卷积核大小", "必做 4", ["k3", "relu_bn", "k7"]),
    "channels": ("输出通道数", "必做 5", ["c3_8", "relu_bn", "c12_32", "c24_64"]),
    "pooling": ("池化方式", "必做 6", ["relu_bn", "maxpool"]),
    "bonus": (
        "经典网络",
        "附加题",
        ["relu_bn", "vgg_bn", "nin_bn", "googlenet_bn", "resnet"],
    ),
}

# 必做 1 的基线曲线（损失、训练误差、测试误差随 epoch 变化）。
CURVE_RUNS = ["sigmoid", "relu_bn"]

BONUS_ONLY = ["vgg_bn", "nin_bn", "googlenet_bn", "resnet"]
MAIN_EXPERIMENTS = [name for name in EXPERIMENTS if name not in BONUS_ONLY]


def run_name(experiment, seed):
    return f"{experiment}_s{seed}"
