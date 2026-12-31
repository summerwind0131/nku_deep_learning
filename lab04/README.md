# 实验四　循环网络与句子生成

用单向字符级 LSTM 在《时间机器》英文原文上学习预测下一个字符。训练一组模型，按课件顺序对 10 条提示词各续写 50 个字符。

## 运行

保留 `lab04/` 目录，在仓库根目录运行。已有环境可直接使用 `D:/conda_envs/dl-lab`，其他环境的依赖见 `requirements.txt`。

```powershell
conda activate D:/conda_envs/dl-lab
python -m lab04.train --help

# 新实验，默认自动选择设备
python -m lab04.train

# 读取最佳权重，打印课件全部续写。方括号内是提示词
python -m lab04.generate

# 从结果文件生成曲线和表格
python -m lab04.plot
```

训练完成时会自动保存 10 条续写。单独生成只需要检查点，无需下载语料或再次训练。

```powershell
# 自定义提示词，使用固定种子做温度采样
python -m lab04.generate --prompt "time traveller" --temperature 0.8 --length 50 --seed 42

# 使用末轮模型进行贪心解码
python -m lab04.generate --checkpoint lab04/results/lstm_s42/last.pth

# 独立短跑、续训到总计 5 轮，再绘图
python -m lab04.train --name demo --epochs 2
python -m lab04.train --resume lab04/results/demo/last.pth --epochs 5
python -m lab04.plot --run lab04/results/demo --report-dir lab04/report/demo
```

新实验使用新的 `--name`。续训保留同目录的 `best.pth` 和 `last.pth`，自动读取原训练参数和数据目录，允许改设备和目标总轮数。生成时 `--temperature 0` 表示贪心解码，正值表示按温度采样。

## 数据与选模

- `data.py` 首次运行下载[教材原文](https://d2l-data.s3-accelerate.amazonaws.com/timemachine.txt)至 `lab04/data/timemachine.txt`。也可以用 `--data-dir` 指定已有该文件的目录。
- 将非英文字母的连续片段替换为单个空格，去除首尾空格并转为小写。词表由空格和 26 个小写字母组成。
- 按原文顺序先切分 90% 训练、5% 验证、5% 测试，再在各段内部构造右移一位的预测目标。各段独立初始化隐藏状态和记忆细胞。训练段分为 32 条连续流，末尾不足整批的字符对舍去。验证和测试各用一条流，覆盖段内全部相邻字符对。
- `model.py` 使用 64 维字符嵌入、单层 256 维 LSTM 和线性输出层。`engine.py` 每 64 步截断梯度，保留同一文本流的上下文。默认 Adam、学习率 0.001、梯度裁剪范数 1、种子 42、训练 100 轮。
- 训练指标在参数更新过程中按字符累计，验证指标用轮末模型计算。困惑度 PPL 为每字符平均交叉熵的指数。按最低验证 PPL 保存最佳模型，训练结束后仅用该模型评估测试集。
- `generate.py` 每条提示词从空状态开始，先读完整提示词，再逐字符续写。提示词可以出现在训练语料中。与训练原文的匹配长度用于观察复述现象，泛化指标取自独立测试段。

## 输出

默认实验目录为 `lab04/results/lstm_s42/`。

| 文件 | 内容 |
|---|---|
| `config.json` | 模型和训练配置、设备、词表、各段字符数 |
| `history.csv` | 逐轮训练与验证损失、PPL、字符准确率（0–1）、吞吐量和耗时 |
| `best.pth`、`last.pth` | 最佳权重和可续训的末轮检查点 |
| `summary.json` | 参数量、最佳轮次、测试指标、累计训练耗时 |
| `generation_history.json` | 第 1、5、10、20、50、100 轮及训练结束时对 `time traveller` 的续写 |
| `generations.json` | 10 条提示词、最佳轮与末轮续写、提示词在训练段中的出现次数、最佳轮续写与训练段的最长连续匹配字符数（不含提示词） |

`plot.py` 从上述 CSV 和 JSON 生成 `report/figures/curves_lstm.png`、`report/tables/summary.csv` 和 `report/tables/generations.csv`。可通过 `--report-dir` 为不同实验指定各自的报告目录。
