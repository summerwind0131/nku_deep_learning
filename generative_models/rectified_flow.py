"""把二维高斯噪声变成双月牙：对应 Lecture 14 的 Rectified Flow。

运行：python generative_models/rectified_flow.py
先读 train() 和 sample()，最后再看画图代码。
时间约定：t=0 是数据，t=1 是噪声，与笔记中的课件一致。
"""

import argparse

import torch
from torch import nn

from common import savefig, set_seed, style_2d_axis, two_moons

import matplotlib.pyplot as plt


def train(model, data, steps):
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []
    for step in range(steps):
        x = data[torch.randint(len(data), (256,))]  # [B, 2]，真实坐标
        z = torch.randn_like(x)                   # [B, 2]，随机噪声
        t = torch.rand(len(x), 1)                 # [B, 1]，每个样本一个时刻

        xt = (1 - t) * x + t * z                 # 在数据和噪声之间插值
        target = z - x                           # 正向速度：数据 -> 噪声
        velocity = model(torch.cat([xt, t], dim=1))  # [B, 3] -> [B, 2]
        loss = (velocity - target).square().mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if (step + 1) % 500 == 0:
            print(f"step {step + 1:4d} | mean MSE: {sum(losses[-500:]) / 500:.4f}")
    return losses


@torch.no_grad()
def sample(model, noise, steps):
    """只给模型噪声，不提供真实样本；用 Euler 法从 t=1 走到 t=0。"""
    x = noise.clone()
    trajectory = [x.clone()]
    dt = 1.0 / steps
    for k in range(steps):
        t = torch.full((len(x), 1), 1.0 - k * dt)
        velocity = model(torch.cat([x, t], dim=1))
        x = x - dt * velocity  # 时间在减小，所以是减号！
        trajectory.append(x.clone())
    return torch.stack(trajectory)  # [steps + 1, N, 2]


def plot_process(data, noise, trajectory):
    fig, axes = plt.subplots(2, 5, figsize=(12, 5), constrained_layout=True)
    steps = len(trajectory) - 1
    for col in range(5):
        t = col / 4
        mixed = (1 - t) * data + t * noise
        axes[0, col].scatter(*mixed.T, s=3, alpha=0.4, color="#4c72b0")
        style_2d_axis(axes[0, col], f"t = {t:.2f}")

        k = round(col * steps / 4)
        axes[1, col].scatter(*trajectory[k].T, s=3, alpha=0.4, color="#dd8452")
        style_2d_axis(axes[1, col], f"t = {1 - k / steps:.2f}")
        # 跟踪同一批噪声中的 8 个点，观察生成路径。
        for j in range(8):
            axes[1, col].plot(*trajectory[: k + 1, j].T, lw=0.8, color="#353535")

    axes[0, 0].set_ylabel("Training paths: data -> noise")
    axes[1, 0].set_ylabel("Generation: noise -> samples")
    fig.suptitle("Rectified Flow: learn velocity, then integrate backward")
    savefig(fig, "rectified_flow")


def plot_steps(model, noise, losses):
    # 固定模型和初始噪声，只改变采样步数，便于比较数值积分误差。
    fig, axes = plt.subplots(1, 5, figsize=(13, 3), constrained_layout=True)
    for ax, steps in zip(axes[:4], [1, 5, 20, 100]):
        points = sample(model, noise, steps)[-1]
        ax.scatter(*points.T, s=3, alpha=0.4, color="#dd8452")
        style_2d_axis(ax, f"{steps} Euler steps")
    axes[4].plot(range(1, len(losses) + 1), losses, alpha=0.65, lw=0.5)
    axes[4].set(title="Training MSE", xlabel="Training step", ylabel="MSE")
    fig.suptitle("Same model, same starting noise")
    savefig(fig, "rectified_flow_steps")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=5000, help="训练更新次数")
    parser.add_argument("--sample-steps", type=int, default=50, help="主图的 Euler 采样步数")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    set_seed(args.seed)

    # CPU 即可运行；数据在本地生成，无需下载。
    data = two_moons(n=4096, seed=args.seed)
    model = nn.Sequential(
        nn.Linear(3, 128), nn.SiLU(),  # 输入为 (横坐标, 纵坐标, t)
        nn.Linear(128, 128), nn.SiLU(),
        nn.Linear(128, 128), nn.SiLU(),
        nn.Linear(128, 2),            # 输出为 (横向速度, 纵向速度)
    )
    losses = train(model, data, args.steps)
    model.eval()

    noise = torch.randn(1500, 2)
    trajectory = sample(model, noise, args.sample_steps)
    plot_process(data[: len(noise)], noise, trajectory)
    plot_steps(model, noise, losses)


if __name__ == "__main__":
    main()
