# 实验二：卷积网络

当前完成 Fashion-MNIST 上的 LeNet 训练入口，支持激活函数、BN、第一层卷积核、通道数和池化方式的对比；附加题提供精简版 VGG、NiN、GoogLeNet 和 ResNet。代码只依赖本目录及第三方库，可独立提交。

保留 `lab02/` 文件夹，在它的上一级目录运行命令。本地使用现有环境：

```powershell
conda activate D:/conda_envs/dl-lab
python -m lab02.train --help
python -m lab02.train --name lenet_baseline --epochs 20
```

其他机器的依赖版本见 `requirements.txt`，PyTorch 的 CPU/CUDA 构建需与机器匹配。首次运行默认下载数据到 `lab02/data/`；已有 Fashion-MNIST 缓存可以通过 `--data-dir` 指定。

## 配置与计算精度

```powershell
# ReLU + BatchNorm
python -m lab02.train --name lenet_relu_bn --activation relu --batch-norm

# CUDA BF16 混合精度
python -m lab02.train --name lenet_bf16 --device cuda --precision bf16

# CUDA FP16 混合精度，自动启用梯度缩放
python -m lab02.train --name lenet_fp16 --device cuda --precision fp16

# 两个后台数据加载进程
python -m lab02.train --name lenet_workers2 --num-workers 2
```

默认使用 FP32。BF16 和 FP16 均通过 autocast 选择运算精度，模型参数保持 FP32；FP16 使用 GradScaler，BF16 不启用梯度缩放。本项目的混合精度入口要求 CUDA，BF16 还要求 GPU 原生支持；CPU 调试使用 FP32。

`num_workers` 是每个加载器的数据加载进程数，命令行写作 `--num-workers`。默认 `0` 表示由主进程加载。Windows 和小图任务中，启动进程的开销可能抵消收益，可以比较 `0`、`2`、`4` 的实际耗时。

## 附加题模型

`--model` 可选 `vgg`、`nin`、`googlenet`、`resnet`，均为面向 28×28 输入的精简版（不 resize，网络更窄更浅），定义在 `models/` 下：

| 模型 | 结构要点 | 参数量 |
|---|---|---|
| `vgg` | 3 个 VGG 块 (1×32, 2×64, 2×128)，两层 512 全连接 + Dropout | 1.14M |
| `nin` | 3 个 NiN 块 (32/64/128) + 输出 NiN 块，全局平均池化代替全连接 | 0.18M |
| `googlenet` | 3×3 首层 + 4 个 Inception 块，全局平均池化 | 0.38M |
| `resnet` | ResNet-18 结构，4 个阶段各 2 个残差块，通道 16/32/64/128 | 0.70M |

```powershell
python -m lab02.train --name vgg --model vgg --device cuda --precision fp16 --batch-size 256
python -m lab02.train --name nin_bn --model nin --batch-norm
```

这些模型统一使用 ReLU；`--activation`、`--first-kernel-size`、`--channels`、`--pooling` 只适用于 LeNet，对其他模型设置会报错。`--batch-norm` 对 VGG、NiN、GoogLeNet 可选；ResNet 始终启用 BatchNorm。

## 数据与指标

官方训练集按类别分层划分为 50,000 张训练图像和 10,000 张验证图像，官方 10,000 张测试图像独立保留。默认划分种子与训练种子均为 42。保持 28×28 输入，使用 ToTensor，不使用数据增强。

训练损失在更新过程中按样本数累计；训练误差在轮末切换到 eval 模式、使用独立加载器计算。训练、验证和测试误差均保存为 0–1 小数。实验方案确定后记录逐轮测试曲线，选模只使用验证误差。

结果保存在 `lab02/results/<name>/`：

- `config.json`：实际训练配置、路径、设备和加载进程数。
- `history.csv`：逐轮损失、误差、学习率和耗时；耗时包含训练与评估，不包含文件保存。
- `best.pth`：验证误差最低的模型；误差相同时保留较早轮次。
- `last.pth`：模型、优化器、调度器、FP16 缩放器、随机状态和指标历史。
- `summary.json`：最佳轮次及其测试结果。

## 续训

保留同一结果目录中的 `best.pth` 和 `last.pth`。训练中断后：

```powershell
python -m lab02.train --resume lab02/results/lenet_fp16/last.pth
```

续训恢复检查点里的训练配置，包括精度和原计划总轮数。当前命令行可改变数据位置、设备和 `--num-workers`；其他训练参数不会覆盖检查点配置。新实验使用新的 `--name`。

独立提交时保留源码、依赖和运行说明；数据集及大体积权重无需随源码打包。运行入口为 `python -m lab02.train`，不是直接运行文件路径。
