"""最小 DDPM：对应笔记 “Diffusion Models / Intuition”。

核心思想：把“去噪”拆成很多小步。网络 f_theta(x_t, t) 只预测噪声 eps，
采样时从纯噪声出发，反复调用同一个网络把噪声一点点擦掉。

    x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps

运行：

    python generative_models/diffusion.py --steps 8000

输出 results/ddpm_2d.png：真实数据、加噪过程、反向采样过程、最终样本和 loss。
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import torch

from common import (
    TimeMLP,
    moving_average,
    savefig,
    set_seed,
    style_2d_axis,
    two_moons,
)


def make_schedule(
    T: int = 500, beta_min: float = 1e-4, beta_max: float = 0.02
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """线性 beta schedule；返回 beta, alpha, alpha_bar。"""
    betas = torch.linspace(beta_min, beta_max, T)
    alphas = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)
    return betas, alphas, alpha_bars


def q_sample(
    x0: torch.Tensor,
    t: torch.Tensor,
    alpha_bars: torch.Tensor,
    noise: torch.Tensor,
) -> torch.Tensor:
    """前向加噪：一步到 t，不需要循环。"""
    a_bar = alpha_bars[t][:, None]
    return a_bar.sqrt() * x0 + (1.0 - a_bar).sqrt() * noise


@torch.no_grad()
def sample(
    model: TimeMLP,
    n: int,
    betas: torch.Tensor,
    alphas: torch.Tensor,
    alpha_bars: torch.Tensor,
    record_steps: set[int] | None = None,
) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    """从 t = T-1 的纯噪声开始，逐步反向去噪。"""
    T = len(betas)
    x = torch.randn(n, 2)
    record_steps = record_steps or set()
    records: dict[int, torch.Tensor] = {T - 1: x.clone()}

    for t in reversed(range(T)):
        t_batch = torch.full((n,), t, dtype=torch.float32)
        eps = model(x, t_batch)

        beta = betas[t]
        alpha = alphas[t]
        a_bar = alpha_bars[t]
        # 由 eps 预测得到的 posterior mean
        mean = (x - beta / (1.0 - a_bar).sqrt() * eps) / alpha.sqrt()

        if t > 0:
            var = beta * (1.0 - alpha_bars[t - 1]) / (1.0 - a_bar)
            x = mean + var.sqrt() * torch.randn_like(x)
        else:
            x = mean

        if t in record_steps:
            records[t] = x.clone()

    return x, records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--T", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)
    data = two_moons(n=8192, noise=0.06, seed=args.seed)

    betas, alphas, alpha_bars = make_schedule(args.T)
    model = TimeMLP(in_dim=2, out_dim=2, hidden=192, depth=3)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    losses: list[float] = []
    for step in range(1, args.steps + 1):
        x0 = data[torch.randint(0, len(data), (args.batch,))]
        t = torch.randint(0, args.T, (args.batch,))
        noise = torch.randn_like(x0)

        x_t = q_sample(x0, t, alpha_bars, noise)
        # 网络只做一件事：看见 x_t 和 t，猜出当初加的噪声
        pred = model(x_t, t.float())
        loss = torch.nn.functional.mse_loss(pred, noise)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        losses.append(loss.item())
        if step % 1000 == 0:
            print(f"step {step:5d}  eps-MSE {loss.item():.4f}")

    # ------------------------------------------------------------------
    # 反向采样
    # ------------------------------------------------------------------
    T = args.T
    record_steps = {T - 1, int(0.75 * T), int(0.5 * T), int(0.25 * T), 0}
    samples, records = sample(model, 1500, betas, alphas, alpha_bars, record_steps)

    # ------------------------------------------------------------------
    # 画图
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(12, 6.6))
    gs = fig.add_gridspec(2, 3, hspace=0.28, wspace=0.08)

    ax = fig.add_subplot(gs[0, 0])
    ax.scatter(data[:, 0], data[:, 1], s=3, alpha=0.35, c="#4c72b0")
    style_2d_axis(ax, "real data")

    # 前向加噪：同一个分布在不同 t 下的样子
    # 反过来画，让 t=0 的数据点压在最上面，否则会被 t=1 的噪声云盖住
    ax = fig.add_subplot(gs[0, 1])
    colors = [plt.cm.viridis(v) for v in torch.linspace(0, 0.95, 5).tolist()]
    fracs = [0.0, 0.25, 0.5, 0.75, 1.0]
    for color, frac in zip(colors[::-1], fracs[::-1]):
        t_idx = int(frac * (T - 1))
        t_vec = torch.full((len(data),), t_idx, dtype=torch.long)
        noisy = q_sample(data, t_vec, alpha_bars, torch.randn_like(data))
        ax.scatter(
            noisy[:, 0], noisy[:, 1], s=2, alpha=0.30, color=color,
            label=f"t={frac:.2f}",
        )
    ax.legend(frameon=False, fontsize=7, markerscale=3, loc="upper right")
    style_2d_axis(ax, "forward process: add noise")

    # 反向采样：同一批粒子被一步步推回数据分布
    ax = fig.add_subplot(gs[0, 2])
    for color, t_idx in zip(colors, [T - 1, int(0.75 * T), int(0.5 * T), int(0.25 * T), 0]):
        pts = records[t_idx]
        ax.scatter(
            pts[:, 0], pts[:, 1], s=2, alpha=0.30, color=color,
            label=f"t={t_idx / (T - 1):.2f}",
        )
    ax.legend(frameon=False, fontsize=7, markerscale=3, loc="upper right")
    style_2d_axis(ax, "reverse process: denoise")

    ax = fig.add_subplot(gs[1, 0])
    ax.scatter(data[:, 0], data[:, 1], s=3, alpha=0.22, c="#4c72b0", label="real")
    ax.scatter(samples[:, 0], samples[:, 1], s=3, alpha=0.35, c="#dd8452", label="generated")
    ax.legend(frameon=False, markerscale=3, loc="upper right")
    style_2d_axis(ax, "generated vs real")

    # 噪声 schedule：alpha_bar 从 1 衰减到接近 0
    ax = fig.add_subplot(gs[1, 1])
    ax.plot(alpha_bars.numpy(), color="#4c72b0")
    ax.set_xlabel("diffusion step t")
    ax.set_ylabel(r"$\bar{\alpha}_t$")
    ax.set_title(r"$\bar{\alpha}_t$: signal kept after t steps")
    ax.grid(alpha=0.25)
    ax.set_ylim(-0.03, 1.03)

    ax = fig.add_subplot(gs[1, 2])
    ax.plot(moving_average(losses), color="#55a868")
    ax.set_xlabel("iteration")
    ax.set_ylabel("eps MSE")
    ax.set_title("training loss")
    ax.set_yscale("log")
    ax.grid(alpha=0.25, which="both")

    fig.suptitle(f"DDPM on two moons (T={T})", y=0.98)
    savefig(fig, "ddpm_2d")


if __name__ == "__main__":
    main()
