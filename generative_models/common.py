"""Lecture 14 生成模型小实验的共享工具。

时间约定与课件一致（务必记住这一点，否则符号会反）：

    t = 0  ->  真实数据 x
    t = 1  ->  纯噪声   z

    x_t = (1 - t) * x + t * z
    v   = z - x                （从数据指向噪声的速度）

采样时从 t = 1 的噪声出发，沿 t 减小的方向积分。
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 无显示器环境也能保存图片

import matplotlib.pyplot as plt
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 160,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def set_seed(seed: int = 0) -> None:
    """固定随机种子，并限制 CPU 线程数（这些小模型用不了太多线程）。"""
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# 2D 玩具数据
# ---------------------------------------------------------------------------
def two_moons(n: int = 4096, noise: float = 0.06, seed: int = 0) -> torch.Tensor:
    """两个交错的半月形，是 2D 生成模型的经典测试集。"""
    from sklearn.datasets import make_moons

    x, _ = make_moons(n_samples=n, noise=noise, random_state=seed)
    x = torch.as_tensor(x, dtype=torch.float32)
    x = x - x.mean(0, keepdim=True)
    x = x / x.std()
    return x


def eight_gaussians(
    n: int = 8192,
    radius: float = 2.2,
    std: float = 0.10,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """8 个高斯团围成一圈，每个团一个类别标签，用来做条件生成。"""
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, 8, (n,), generator=g)
    angles = 2 * math.pi * y.float() / 8
    centers = torch.stack([radius * torch.cos(angles), radius * torch.sin(angles)], dim=1)
    x = centers + std * torch.randn((n, 2), generator=g)
    return x, y


# ---------------------------------------------------------------------------
# 网络
# ---------------------------------------------------------------------------
def time_features(t: torch.Tensor, n_freqs: int = 8) -> torch.Tensor:
    """把标量 t 变成 Fourier 特征，让 MLP 能分辨不同的噪声等级。

    t 直接输入时数值只在 [0, 1]，网络很难学到“高频”的时间变化；
    sin/cos(2^k * pi * t) 给网络提供了多尺度的时钟。
    """
    if t.dim() == 0:
        t = t[None]
    freqs = (2.0 ** torch.arange(n_freqs, device=t.device)) * math.pi
    angles = t[:, None] * freqs[None, :]
    return torch.cat([t[:, None], torch.sin(angles), torch.cos(angles)], dim=1)


class TimeMLP(nn.Module):
    """输入 (x_t, t)，输出与 x 同形状的向量（速度 v 或噪声 eps）。"""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden: int = 128,
        depth: int = 3,
        n_freqs: int = 8,
    ) -> None:
        super().__init__()
        self.n_freqs = n_freqs
        dims = [in_dim + 1 + 2 * n_freqs] + [hidden] * depth + [out_dim]
        layers: list[nn.Module] = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.SiLU())
        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, time_features(t, self.n_freqs)], dim=1))


# ---------------------------------------------------------------------------
# 画图
# ---------------------------------------------------------------------------
def style_2d_axis(ax: plt.Axes, title: str = "", lim: float = 3.2) -> None:
    ax.set_aspect("equal")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title)


def moving_average(xs: list[float], k: int = 100) -> torch.Tensor:
    """滑动平均，仅用于把训练曲线画得干净一点。"""
    if len(xs) < k:
        return torch.tensor(xs)
    x = torch.tensor(xs)
    return torch.nn.functional.avg_pool1d(x[None, None], k, stride=1)[0, 0]


def savefig(fig: plt.Figure, name: str) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {path}")
    return path
