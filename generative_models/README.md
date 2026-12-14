# Lecture 14 生成模型：五个可以跑的小实验

对应笔记：`03 Knowledge/cs231n/Lecture 14 Generative Models.md`。

笔记覆盖了 GAN、Diffusion、Rectified Flow、Conditional Rectified Flow、CFG、Latent Diffusion。
这里用 **2D 点云 + 8×8 手写数字** 把这些概念各写成一个短脚本，CPU 几分钟就能跑完。
目标不是刷指标，而是把课件里的公式变成可以改、可以看的东西。

## 快速开始

在仓库根目录运行（需要 `torch`、`matplotlib`、`scikit-learn`）：

```bash
python generative_models/gan.py
python generative_models/diffusion.py
python generative_models/rectified_flow.py
python generative_models/conditional_flow.py
python generative_models/latent_flow.py
```

所有图片写到 `generative_models/results/`。默认参数下每个脚本约 30 秒到 3 分钟（CPU）。

如果使用仓库里的 conda 环境：

```powershell
& 'D:\conda_envs\dl-lab\python.exe' generative_models/gan.py
```

## 代码地图

| 笔记小节 | 脚本 | 主要输出 |
| --- | --- | --- |
| Generative Adversarial Networks | `gan.py` | `gan_2d.png`, `gan_latent.png` |
| Diffusion Models: Intuition | `diffusion.py` | `ddpm_2d.png` |
| Rectified Flow / Sampling | `rectified_flow.py` | `rectified_flow.png`, `rectified_flow_steps.png` |
| Conditional Rectified Flow / CFG | `conditional_flow.py` | `conditional_flow.png`, `conditional_cfg.png` |
| Latent Diffusion Models | `latent_flow.py` | `latent_ae.png`, `latent_digits.png` |

`common.py` 放共享的 2D 数据、时间特征和画图工具。每个脚本都能单独阅读，先看 `main()` 里的训练循环，再看画图。

## 先统一时间约定

所有 flow 脚本沿用课件的约定，**不要和 DDPM 的 t 混淆**：

```text
t = 0  ->  真实数据 x
t = 1  ->  纯噪声   z

x_t = (1 - t) * x + t * z
v   = z - x          # 从数据指向噪声
```

训练时网络学 `v`；采样时从 `t=1` 的噪声出发，沿时间减小的方向做 Euler：

```python
x = x - v / steps
```

负号来自“时间在减小”。如果把它改成加号，样本会朝相反方向跑——这是一个很好的自检。

DDPM 用的是另一套离散时刻和 `alpha_bar`，但思想相同：先把数据破坏成噪声，再学一个网络把噪声一步步去掉。

---

## 1. GAN：没有一条能代表“生成质量”的 loss

`gan.py` 训练一个 2D 生成器 `G(z)` 和判别器 `D(x)`：

- `D` 尽量把真实点判 1、生成点判 0；
- `G` 用 non-saturating loss，尽量让 `D(G(z))` 判 1；
- 隐空间只有 2 维，方便想象 `z -> x` 的映射。

图中可以看到：训练 200 步时生成点还是一团斜云，1000 步后已经覆盖两个半月，但**两个半月之间的空隙也被填上了**。这不是训练没收敛，而是 GAN 只要求“看起来像”，不要求覆盖每个模式。

`gan_latent.png` 把 `z` 的极角染成颜色：左图是隐空间，右图是 `G(z)`。颜色在月牙上被拉伸、折叠，说明生成器学到的不是简单的旋转，而是一个把 2D 高斯“摊开”到数据流形上的映射。这就是笔记里 “GANs: latent space” 想强调的东西。

同时，D loss 很快停在 `2 ln 2 ≈ 1.386`、G loss 停在 `ln 2 ≈ 0.693`，看起来像“收敛”，但样本仍不完美。这正是笔记里说的：**GAN 没有 overall loss 可以最小化，也没有可靠的训练曲线**。想改善可以试更大的网络、更多步数、谱归一化、TTUR、或者换 WGAN-GP。

## 2. DDPM：反复调用同一个去噪网络

`diffusion.py` 用 500 步线性 `beta`：

```text
x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps
```

训练时随机抽 `t`，让网络 `eps_theta(x_t, t)` 预测当初加的噪声；采样时从 `x_T ~ N(0, I)` 开始，按 `t = T-1, ..., 0` 逐步去噪。

图中四块值得对照：

- 上排中间：前向加噪，`t` 越大点云越接近各向同性高斯；
- 上排右边：反向去噪，同一批粒子被逐渐推回两个半月；
- 下排左边：最终生成分布与真实分布基本重合；
- 下排中间：`alpha_bar_t` 在前 100 步还接近 1，后面才快速衰减——这就是“先轻微加噪、后完全破坏”的 schedule。

这里网络只预测 `eps`，但也可以等价地预测 `x_0` 或 `v`；DDPM 的 `eps` 与 score `∇ log p(x_t)` 只差一个系数。

## 3. Rectified Flow：四行训练，一个 Euler 积分

`rectified_flow.py` 和课件伪代码几乎逐行对应：

```python
z = torch.randn_like(x)
t = torch.rand(...)
xt = (1 - t) * x + t * z
loss = ((z - x) - model(xt, t)).square().mean()
```

上排五张图是训练时的直线插值：`t=0` 是数据，`t=1` 是噪声。下排五张图是训练后从**全新噪声**出发的生成过程。黑线跟踪 8 个粒子，可以看到轨迹并不是训练时那条直线——网络学的是条件平均速度，不是记住每个配对。

`rectified_flow_steps.png` 固定模型和初始噪声，只改变 Euler 步数：

- 1 步：所有点被推到同一个小区域，完全失败；
- 5 步：已经能看出两个半月；
- 20 / 100 步：继续变细。

这说明“路径越直，少步数采样越好”。课件里的 rectified flow 用独立配对训练，路径仍有弯曲；如果做 **reflow**（用模型自己生成的 `(z, x)` 配对再训练一次），轨迹会更直，1–4 步采样才真正可用。当前脚本只实现一次训练，reflow 留作练习。

## 4. Conditional Rectified Flow + CFG

`conditional_flow.py` 把数据换成 8 个围成圈的高斯团，每个团一个类别 `y`：

- 网络输入从 `(x_t, t)` 变成 `(x_t, t, y)`，`y` 通过 embedding 拼进去；
- 训练时以 `--drop-label` 的概率把 `y` 换成 `null`，让同一个网络同时学会条件和无条件速度；
- 采样时用 CFG：

```text
v = v_uncond + s * (v_cond - v_uncond)
```

`s=0` 是无条件（生成整个环），`s=1` 是普通条件模型（每个类别一个团），`s=3/7` 是外推。

`conditional_cfg.png` 很清楚：`s=0` 时所有类别混成一圈；`s=1` 时八个团分开；`s=3` 时团被压扁、多样性下降；`s=7` 时几乎变成几个点。**CFG 是在用多样性换条件一致性**，真实文生图里 `s` 通常取 5–10，太大就会过饱和、重复。

## 5. Latent Diffusion：在压缩后的空间里生成

`latent_flow.py` 对应课件三栏图：

1. 训练一个 `64 -> 128 -> 32 -> 8` 的 encoder，以及镜像 decoder，把 8×8 数字压到 8 维；
2. 冻结 encoder，在 8 维 latent 上训练 class-conditional rectified flow；
3. 从高斯噪声采样 latent，再 decode 成图像。

`latent_ae.png` 左边是原图与重建（8 维瓶颈下已经能认出数字），右边是 latent 的 PCA：同一类别的 latent 聚在一起，说明 encoder 保留了语义。`latent_digits.png` 是每类采样 10 张的结果，能看出类别，但比真实数字模糊、带高频噪点——因为这里只是 8 维 latent + 小 MLP decoder，真实 LDM 用预训练 VAE 和更大的 U-Net/DiT。

这个实验最重要的观察是：**生成模型不需要直接建模 64 维像素，只要在低维 latent 上建模，再让 decoder 负责细节**。文本条件在真实系统里由 cross-attention 注入，这里用类别 embedding 代替。

---

## 笔记里两个空小节可以这样补

### Optimal Prediction

固定 `(x_t, t)` 时，最小化 MSE 的最优预测是条件期望：

```text
f*(x_t, t) = E[z - x | x_t]
```

因为 `z` 和 `x` 是独立采样的，同一个 `x_t` 可能来自不同的 `(x, z)` 配对；网络不可能知道具体是哪一对，只能输出这些配对的平均速度。这也解释了为什么训练 loss 不会降到 0：**target 本身有随机性，最优的 MSE 是条件方差**。DDPM 里的 `eps` 预测同理，最优值是 `E[eps | x_t]`，它与 score 成正比。

### Noise scheme

“噪声方案”至少有三层可以调：

1. **时间怎么采**：课件用 `t ~ U[0,1]`；也可以让 `t` 更集中在 0 或 1 附近（logit-normal），等价于给不同噪声等级加权；
2. **噪声长什么样**：flow 用标准高斯 `z`；DDPM 用 `beta_t` / `alpha_bar_t` 控制信噪比，线性 schedule 和 cosine schedule 的收敛速度不同；
3. **路径怎么走**：这里是直线插值；DDPM 是逐步加噪的 Markov 链；两者对应的 ODE/SDE 不同，但都可以看成“把噪声输运到数据”。

如果只想改一个参数感受一下，先动 `diffusion.py --T`（如 100 / 1000）和 `rectified_flow.py --sample-steps`。

## 建议的动手顺序

1. 跑 `gan.py`，把 `--steps` 改成 1000 / 12000，观察“loss 不变但样本变好/变坏”。
2. 跑 `diffusion.py --T 100` 和 `--T 1000`，比较采样时间和样本质量。
3. 跑 `rectified_flow.py --sample-steps 1`，再改成 5 / 20 / 100，理解“少步数”依赖路径直不直。
4. 跑 `conditional_flow.py`，把 `--drop-label` 改成 0.5，再看 CFG 图有没有变化。
5. 跑 `latent_flow.py --latent-dim 16`，比较重建和生成；再把 `--flow-steps` 加到 15000。

## 和真实模型的距离

这些脚本刻意做小：2D 数据、MLP、无卷积、无注意力、无大规模数据。它们能帮你检查自己是否理解**训练目标、时间约定、采样方向、条件注入、latent 压缩**，但不能直接迁移到 ImageNet 规模。真正跑图像生成时，还要处理：

- 更大的网络（U-Net / DiT）和更精细的噪声 schedule；
- VAE 的 KL 正则与 scaling factor；
- 文本编码器、cross-attention、无分类器引导；
- 混合精度、EMA、分布式训练和采样加速（DDIM、DPM-Solver、蒸馏）。

## 文件说明

```text
generative_models/
├── common.py              # 2D 数据、Fourier 时间特征、TimeMLP、画图
├── gan.py                 # 最小 GAN
├── diffusion.py           # 最小 DDPM
├── rectified_flow.py      # 课件四行训练 + Euler 采样
├── conditional_flow.py    # 条件 flow + CFG
├── latent_flow.py         # AE + latent flow（digits）
└── results/               # 运行后生成的图
```

参考：

- [Flow Straight and Fast (Rectified Flow)](https://arxiv.org/abs/2209.03003)
- [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747)
- [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598)
- [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752)
