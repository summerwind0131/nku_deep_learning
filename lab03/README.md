# 实验三：优化器调试（Fashion-MNIST + LeNet）

在实验二（Fashion-MNIST + LeNet）的基础上开展优化器系统对比实验，覆盖参数初始化、批量大小、学习率调度、Adam、SGD+动量法/Nesterov 加速、权重衰减及 AdamW vs Adam。

在 `lab03/` 的上一级目录（仓库根目录）运行命令，本地可先激活环境：

```powershell
conda activate D:/conda_envs/dl-lab
```

## 快速预览与运行脚本

```powershell
# 1. 查看所有必做 + 附加题实验计划（不启动训练）
python -m lab03.run_experiments --bonus --dry-run

# 2. 运行全部必做实验（可加 --data-dir lab02/data 复用实验二已下载的数据集）
python -m lab03.run_experiments --data-dir lab02/data

# 3. 追加运行全部附加题实验
python -m lab03.run_experiments --bonus --data-dir lab02/data

# 4. 只运行某个对比组或指定实验
python -m lab03.run_experiments --group init --data-dir lab02/data
python -m lab03.run_experiments --only bs_1 bs_50000 --data-dir lab02/data
```

已完成（存在 `summary.json`）的实验会自动跳过；中断且保留了 `last.pth` 的实验会自动从断点续训。

## 单实验调试与续训

```powershell
# 查看全部训练参数
python -m lab03.train --help

# 手动运行单个自定义配置
python -m lab03.train --name custom_adamw --optimizer adamw --lr 0.001 --weight-decay 0.01 --scheduler warmup_cosine --epochs 40 --data-dir lab02/data

# 从检查点续训或延长轮数
python -m lab03.train --resume lab03/results/init_he_s42/last.pth --epochs 60 --data-dir lab02/data
```

## 图表与汇总生成

```powershell
python -m lab03.plot
```

生成结果保存在 `lab03/report/figures/` 和 `lab03/report/tables/`：
- `compare_init.png`：必做 1A（高斯、Xavier、He 初始化）
- `compare_batch_size.png` & `special_batch_size_time.png`：必做 1B（不同批量大小及 11.5.4 节时间-损失收敛曲线）
- `compare_scheduler.png` & `special_lr_schedules.png`：必做 1C（11.11.3 节 7 种以上学习率调度策略）
- `compare_adam.png`：必做 2（Adam vs SGD）
- `compare_momentum_nesterov.png` & `compare_sgd_wd.png`：附加题 1（动量法、权重衰减、Nesterov）
- `compare_adam_vs_adamw.png` & `special_weight_decay_adamw.png`：附加题 2（Adam vs AdamW 权重衰减机制及权重范数演化）
- `compare_summary.png`、`summary.csv`、`summary.md`：全量汇总对比
