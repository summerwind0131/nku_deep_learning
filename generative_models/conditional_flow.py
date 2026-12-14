"""Conditional Rectified Flow + Classifier-Free Guidance (CFG)。

对应笔记的：
  - Conditional Rectified Flow：给速度网络额外输入类别 y
  - Classifier-Free Guidance：训练时随机把 y 换成 null，采样时放大条件方向

数据是 8 个围成一圈的高斯团，每个团一个类别。

运行：

    python generative_models/conditional_flow.py --steps 6000

输出：
  results/conditional_flow.png  每个类别单独采样
  results/conditional_cfg.png   同一个模型，不同 CFG 强度 s 的效果
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import torch
from torch import nn

from common import (
    eight_gaussians,
    moving_average,
    savefig,
    set_seed,
    style_2d_axis,
    time_features,
)

N_CLASSES = 8
NULL_CLASS = N_CLASSES  # 额外的“无条件”类别


class ConditionalVelocity(nn.Module):
    """v_theta(x_t, t, y)：输入位置、时间、类别，输出速度。"""

    def __init__(self, hidden: int = 128, emb_dim: int = 16) -> None:
        super().__init__()
        self.emb = nn.Embedding(N_CLASSES + 1, emb_dim)
        in_dim = 2 + 1 + 2 * 8 + emb_dim  # x + t + Fourier(t) + y
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        tf = time_features(t, n_freqs=8)
        h = torch.cat([x, tf, self.emb(y)], dim=1)
        return self.net(h)


@torch.no_grad()
def sample(
    model: ConditionalVelocity,
    y: torch.Tensor,
    n: int,
    steps: int,
    guidance: float = 1.0,
) -> torch.Tensor:
    """CFG 采样。

    v = v_uncond + s * (v_cond - v_uncond)
      s = 0 -> 完全无条件
      s = 1 -> 普通条件模型
      s > 1 -> 外推，强化条件
    """
    x = torch.randn(n, 2)
    y_cond = torch.full((n,), int(y), dtype=torch.long)
    y_null = torch.full((n,), NULL_CLASS, dtype=torch.long)

    for i in range(steps):
        t = torch.full((n,), 1.0 - i / steps)
        v_cond = model(x, t, y_cond)
        if guidance == 1.0:
            v = v_cond
        else:
            v_uncond = model(x, t, y_null)
            v = v_uncond + guidance * (v_cond - v_uncond)
        x = x - v / steps
    return x


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--drop-label", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)
    data, labels = eight_gaussians(n=8192, seed=args.seed)

    model = ConditionalVelocity()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    losses: list[float] = []
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, len(data), (args.batch,))
        x, y = data[idx], labels[idx]
        z = torch.randn_like(x)
        t = torch.rand(args.batch)

        # CFG 训练：随机丢掉标签，让同一个网络同时学会条件和无条件速度
        drop = torch.rand(args.batch) < args.drop_label
        y = torch.where(drop, torch.full_like(y, NULL_CLASS), y)

        x_t = (1.0 - t[:, None]) * x + t[:, None] * z
        v_pred = model(x_t, t, y)
        loss = torch.nn.functional.mse_loss(v_pred, z - x)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        losses.append(loss.item())
        if step % 1000 == 0:
            print(f"step {step:5d}  v-MSE {loss.item():.4f}")

    # ------------------------------------------------------------------
    # 每个类别单独采样
    # ------------------------------------------------------------------
    colors = plt.cm.tab10(torch.arange(N_CLASSES).numpy() / 10)
    per_class = 300
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.2), constrained_layout=True)
    for k, ax in enumerate(axes.ravel()):
        # 每一格都淡淡画出全部数据，方便看清当前类别在环上的位置
        ax.scatter(data[:, 0], data[:, 1], s=1.5, alpha=0.05, c="#999999")
        real = data[labels == k]
        ax.scatter(real[:, 0], real[:, 1], s=6, alpha=0.35, c="#777777")
        pts = sample(model, torch.tensor(k), per_class, steps=60)
        ax.scatter(pts[:, 0], pts[:, 1], s=5, alpha=0.5, color=colors[k])
        style_2d_axis(ax, f"y = {k}", lim=2.6)
    fig.suptitle("Conditional Rectified Flow: one velocity field, eight conditions", y=1.02)
    savefig(fig, "conditional_flow")

    # ------------------------------------------------------------------
    # CFG：s = 0 / 1 / 3 / 7
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.9), constrained_layout=True)
    for ax, s in zip(axes, [0.0, 1.0, 3.0, 7.0]):
        for k in range(N_CLASSES):
            pts = sample(model, torch.tensor(k), 180, steps=50, guidance=s)
            ax.scatter(pts[:, 0], pts[:, 1], s=2.5, alpha=0.40, color=colors[k])
        style_2d_axis(ax, f"guidance s = {s:g}")
    axes[0].set_ylabel("all classes overlaid")
    fig.suptitle(
        "Classifier-Free Guidance: v = v_uncond + s * (v_cond - v_uncond)",
        y=1.05,
    )
    savefig(fig, "conditional_cfg")

    # 训练曲线留作参考
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot(moving_average(losses), color="#55a868")
    ax.set(xlabel="iteration", ylabel="v MSE", title="conditional flow training")
    ax.grid(alpha=0.25)
    savefig(fig, "conditional_flow_loss")


if __name__ == "__main__":
    main()
