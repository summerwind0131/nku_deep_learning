"""最小的 2D GAN：对应笔记的 “Generative Adversarial Networks(GANs)”。

GAN 没有“总体 loss”可以最小化，只有生成器和判别器两个互相拉扯的目标。
运行：

    python generative_models/gan.py --steps 6000

输出 results/gan_2d.png 和 results/gan_latent.png：真实数据、不同训练阶段的
生成样本、两条 loss 曲线，以及隐空间颜色映射。
可以观察到：即使样本变好，G/D loss 也不会像分类任务那样单调下降。
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import torch
from torch import nn

from common import RESULTS, moving_average, savefig, set_seed, style_2d_axis, two_moons


class Generator(nn.Module):
    """z ~ N(0, I)  ->  x。隐空间只有 2 维，方便想象。"""

    def __init__(self, z_dim: int = 2, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class Discriminator(nn.Module):
    """x -> 一个标量 logit：越大越像真实数据。"""

    def __init__(self, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden, hidden),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden, hidden),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cpu")

    data = two_moons(n=8192, noise=0.06, seed=args.seed).to(device)

    G = Generator().to(device)
    D = Discriminator().to(device)
    opt_g = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=args.lr, betas=(0.5, 0.999))
    bce = nn.BCEWithLogitsLoss()

    # 固定一组噪声，便于比较不同训练阶段的生成结果
    z_eval = torch.randn(1500, 2, device=device)
    snapshots: dict[int, torch.Tensor] = {0: G(z_eval).detach().cpu()}
    snap_steps = {200, 1000, args.steps}

    g_losses: list[float] = []
    d_losses: list[float] = []

    for step in range(1, args.steps + 1):
        # ---- 1) 更新判别器：真样本判 1，假样本判 0 ----
        x = data[torch.randint(0, len(data), (args.batch,), device=device)]
        z = torch.randn(args.batch, 2, device=device)
        fake = G(z)

        d_real = D(x)
        d_fake = D(fake.detach())
        d_loss = bce(d_real, torch.ones_like(d_real)) + bce(
            d_fake, torch.zeros_like(d_fake)
        )

        opt_d.zero_grad(set_to_none=True)
        d_loss.backward()
        opt_d.step()

        # ---- 2) 更新生成器：骗过判别器（non-saturating loss）----
        z = torch.randn(args.batch, 2, device=device)
        fake = G(z)
        d_out = D(fake)
        g_loss = bce(d_out, torch.ones_like(d_out))

        opt_g.zero_grad(set_to_none=True)
        g_loss.backward()
        opt_g.step()

        g_losses.append(g_loss.item())
        d_losses.append(d_loss.item())

        if step in snap_steps:
            snapshots[step] = G(z_eval).detach().cpu()
        if step % 1000 == 0:
            print(f"step {step:5d}  D {d_loss.item():.3f}  G {g_loss.item():.3f}")

    # ------------------------------------------------------------------
    # 画图
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(11, 6.6))
    gs = fig.add_gridspec(2, 3, hspace=0.25, wspace=0.1)

    ax = fig.add_subplot(gs[0, 0])
    ax.scatter(data[:, 0], data[:, 1], s=3, alpha=0.35, c="#4c72b0")
    style_2d_axis(ax, "real data")

    order = [0, 200, 1000, args.steps]
    positions = [(0, 1), (0, 2), (1, 0), (1, 1)]
    for step, (row, col) in zip(order, positions):
        if step not in snapshots:
            continue
        ax = fig.add_subplot(gs[row, col])
        pts = snapshots[step]
        ax.scatter(pts[:, 0], pts[:, 1], s=3, alpha=0.4, c="#dd8452")
        style_2d_axis(ax, f"G samples @ step {step}")

    ax = fig.add_subplot(gs[1, 2])
    ax.plot(moving_average(d_losses), lw=1.2, label="D loss")
    ax.plot(moving_average(g_losses), lw=1.2, label="G loss")
    ax.set_xlabel("iteration")
    ax.set_ylabel("BCE loss")
    ax.set_title("two losses, no single objective")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)

    fig.suptitle("GAN on two moons (z_dim=2)", y=0.98)
    savefig(fig, "gan_2d")

    # ------------------------------------------------------------------
    # 隐空间视角：z 的极角 -> 颜色，看 G 如何把 2D 噪声折叠到月牙上
    # ------------------------------------------------------------------
    with torch.no_grad():
        z = torch.randn(4000, 2)
        fake = G(z)
    angle = torch.atan2(z[:, 1], z[:, 0])

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 4.2))
    for ax, pts, title in [
        (axes[0], z, r"latent $z \sim N(0, I)$"),
        (axes[1], fake, r"generated $G(z)$"),
    ]:
        ax.scatter(pts[:, 0], pts[:, 1], c=angle, cmap="hsv", s=4, alpha=0.8)
        style_2d_axis(ax, title, lim=3.0)
    fig.suptitle("latent space: same color = same angle in z", y=1.02)
    savefig(fig, "gan_latent")

    # 保存最终生成样本，供其他脚本/检查使用
    RESULTS.mkdir(parents=True, exist_ok=True)
    torch.save(G(z_eval).detach().cpu(), RESULTS / "gan_samples.pt")


if __name__ == "__main__":
    main()
