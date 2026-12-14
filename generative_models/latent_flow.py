"""Latent Diffusion / Latent Flow：对应笔记 “Latent Diffusion Models”。

流程和课件三栏图一致：

    1. 训练 encoder + decoder，把 8x8 手写数字压到 8 维 latent；
    2. 冻结 encoder，在 latent 上训练 class-conditional rectified flow；
    3. 从高斯噪声采样 latent，再交给 decoder 变成图像。

这里用 sklearn 自带的 digits（1797 张 8x8 灰度图），CPU 几分钟内跑完。

运行：

    python generative_models/latent_flow.py

输出：
  results/latent_ae.png         重建效果 + latent PCA
  results/latent_digits.png     每个类别生成 10 张
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import torch
from torch import nn

from common import moving_average, savefig, set_seed, time_features

N_CLASSES = 10
LATENT_DIM = 8


class AutoEncoder(nn.Module):
    """64 -> 128 -> 32 -> latent_dim，再镜像解码回 64 维像素。"""

    def __init__(self, latent_dim: int = LATENT_DIM) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(64, 128),
            nn.GELU(),
            nn.Linear(128, 32),
            nn.GELU(),
            nn.Linear(32, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.GELU(),
            nn.Linear(32, 128),
            nn.GELU(),
            nn.Linear(128, 64),
            nn.Tanh(),  # 像素被归一化到 [-1, 1]
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))


class LatentVelocity(nn.Module):
    """在 latent 空间里的条件速度场 v(z_t, t, y)。"""

    def __init__(self, latent_dim: int = LATENT_DIM, hidden: int = 128) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.emb = nn.Embedding(N_CLASSES, 16)
        in_dim = latent_dim + 1 + 2 * 8 + 16
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, latent_dim),
        )

    def forward(self, z: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        h = torch.cat([z, time_features(t, n_freqs=8), self.emb(y)], dim=1)
        return self.net(h)


def load_digits() -> tuple[torch.Tensor, torch.Tensor]:
    from sklearn.datasets import load_digits

    d = load_digits()
    x = torch.as_tensor(d.data, dtype=torch.float32) / 8.0 - 1.0  # 0..16 -> -1..1
    y = torch.as_tensor(d.target, dtype=torch.long)
    return x, y


def train_ae(
    ae: AutoEncoder, x: torch.Tensor, epochs: int, batch: int, lr: float
) -> list[float]:
    opt = torch.optim.Adam(ae.parameters(), lr=lr)
    losses: list[float] = []
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(len(x))
        total = 0.0
        for i in range(0, len(x), batch):
            idx = perm[i : i + batch]
            recon = ae(x[idx])
            loss = torch.nn.functional.mse_loss(recon, x[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
            losses.append(loss.item())
        if epoch % 50 == 0 or epoch == 1:
            print(f"AE epoch {epoch:3d}  recon MSE {total / len(x):.4f}")
    return losses


@torch.no_grad()
def sample_latent(
    model: LatentVelocity, y: torch.Tensor, n: int, steps: int
) -> torch.Tensor:
    z = torch.randn(n, model.latent_dim)
    y = torch.full((n,), int(y), dtype=torch.long)
    for i in range(steps):
        t = torch.full((n,), 1.0 - i / steps)
        z = z - model(z, t, y) / steps
    return z


def pca_2d(z: torch.Tensor) -> torch.Tensor:
    zc = z - z.mean(0, keepdim=True)
    _, _, vh = torch.linalg.svd(zc, full_matrices=False)
    return zc @ vh[:2].T


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ae-epochs", type=int, default=300)
    parser.add_argument("--flow-steps", type=int, default=8000)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--latent-dim", type=int, default=LATENT_DIM)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)
    x, labels = load_digits()
    print(f"digits: {tuple(x.shape)}, {N_CLASSES} classes")

    # ------------------------------------------------------------------
    # 1) encoder + decoder
    # ------------------------------------------------------------------
    ae = AutoEncoder(args.latent_dim)
    ae_losses = train_ae(ae, x, args.ae_epochs, args.batch, lr=1e-3)
    ae.eval()

    with torch.no_grad():
        z_all = ae.encode(x)
        z_mean = z_all.mean(0, keepdim=True)
        z_std = z_all.std(0, keepdim=True) + 1e-6
        z_norm = (z_all - z_mean) / z_std
        recon = ae(x)

    # ------------------------------------------------------------------
    # 2) 冻结 encoder，在 latent 上训练 flow
    # ------------------------------------------------------------------
    flow = LatentVelocity(args.latent_dim)
    opt = torch.optim.Adam(flow.parameters(), lr=1e-3)

    losses: list[float] = []
    for step in range(1, args.flow_steps + 1):
        idx = torch.randint(0, len(x), (args.batch,))
        z0 = z_norm[idx]
        y = labels[idx]
        noise = torch.randn_like(z0)
        t = torch.rand(args.batch)

        z_t = (1.0 - t[:, None]) * z0 + t[:, None] * noise
        loss = torch.nn.functional.mse_loss(flow(z_t, t, y), noise - z0)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        losses.append(loss.item())
        if step % 1000 == 0:
            print(f"flow step {step:5d}  v-MSE {loss.item():.4f}")

    # ------------------------------------------------------------------
    # 3) 采样 latent -> decoder -> 图像
    # ------------------------------------------------------------------
    per_class = 10
    generated = torch.zeros(N_CLASSES * per_class, 64)
    for k in range(N_CLASSES):
        z = sample_latent(flow, torch.tensor(k), per_class, steps=100)
        z = z * z_std + z_mean
        with torch.no_grad():
            generated[k * per_class : (k + 1) * per_class] = ae.decode(z)

    # ------------------------------------------------------------------
    # 画图 1：重建 + latent PCA
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(13, 4.0))
    gs = fig.add_gridspec(
        2, 11, width_ratios=[1] * 10 + [3.4], hspace=0.05, wspace=0.18
    )

    show_idx = torch.tensor([(labels == k).nonzero()[0].item() for k in range(10)])
    for row, (img, title) in enumerate(
        [(x[show_idx], "real"), (recon[show_idx], "reconstructed")]
    ):
        for j in range(10):
            ax = fig.add_subplot(gs[row, j])
            ax.imshow(img[j].reshape(8, 8), cmap="gray", vmin=-1, vmax=1)
            ax.axis("off")
            if j == 0:
                ax.set_title(title, loc="left", fontsize=10)

    ax = fig.add_subplot(gs[:, 10])
    proj = pca_2d(z_norm)
    for k in range(N_CLASSES):
        ax.scatter(
            proj[labels == k, 0], proj[labels == k, 1],
            s=6, alpha=0.55, label=str(k),
        )
    ax.set(title="latent PCA (color = digit)", xlabel="PC 1", ylabel="PC 2")
    ax.legend(frameon=False, fontsize=6, ncol=2, markerscale=1.5)
    ax.grid(alpha=0.2)

    fig.suptitle("step 1-2: compress digits to 8-D, then model latents", y=1.0)
    savefig(fig, "latent_ae")

    # ------------------------------------------------------------------
    # 画图 2：生成结果，每行一个类别
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(N_CLASSES, per_class, figsize=(6.4, 6.6))
    for k in range(N_CLASSES):
        for j in range(per_class):
            ax = axes[k, j]
            ax.imshow(generated[k * per_class + j].reshape(8, 8), cmap="gray", vmin=-1, vmax=1)
            ax.axis("off")
    fig.suptitle("step 3: sample latent -> decode (one row per class)", y=0.98)
    savefig(fig, "latent_digits")

    # 训练曲线
    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    axes[0].plot(moving_average(ae_losses), color="#4c72b0")
    axes[0].set(title="autoencoder recon MSE", xlabel="iteration")
    axes[1].plot(moving_average(losses), color="#55a868")
    axes[1].set(title="latent flow v MSE", xlabel="iteration")
    for ax in axes:
        ax.grid(alpha=0.25)
    savefig(fig, "latent_losses")


if __name__ == "__main__":
    main()
