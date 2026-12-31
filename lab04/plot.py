"""根据单次训练结果生成报告曲线和汇总表，无需数据集或模型权重。"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from .config import BASE_DIR

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 10.5


def plot_curves(history, best_epoch, path):
    epochs = [int(row["epoch"]) for row in history]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), layout="constrained")
    panels = [("loss", "交叉熵损失"), ("ppl", "困惑度 PPL"), ("accuracy", "字符准确率 (%)")]
    for ax, (key, ylabel) in zip(axes.flat, panels):
        scale = 100 if key == "accuracy" else 1
        for split, label, color in [("train", "训练", "#1f77b4"), ("val", "验证", "#d95f02")]:
            values = [float(row[f"{split}_{key}"]) * scale for row in history]
            ax.plot(epochs, values, label=label, color=color, marker="o", markersize=3,
                    markevery=max(1, len(epochs) // 10))
        ax.axvline(best_epoch, linestyle="--", color="0.4", label=f"最佳轮 {best_epoch}")
        ax.set_ylabel(ylabel)
        ax.legend()

    axes[1, 1].plot(epochs, [float(row["tokens_per_second"]) for row in history],
                    color="#2ca02c", marker="o", markersize=3, markevery=max(1, len(epochs) // 10))
    axes[1, 1].set_ylabel("训练吞吐量（字符/秒）")
    for ax in axes.flat:
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.25)
    fig.suptitle("《时间机器》字符级 LSTM 训练曲线")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="lab04 绘图与汇总")
    parser.add_argument("--run", type=Path, default=BASE_DIR / "results/lstm_s42")
    parser.add_argument("--report-dir", type=Path, default=BASE_DIR / "report")
    args = parser.parse_args()
    with (args.run / "history.csv").open(encoding="utf-8", newline="") as f:
        history = list(csv.DictReader(f))
    summary = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    examples = json.loads((args.run / "generations.json").read_text(encoding="utf-8"))

    figures, tables = args.report_dir / "figures", args.report_dir / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    plot_curves(history, summary["best_epoch"], figures / "curves_lstm.png")
    for name, rows in [("summary", [summary]), ("generations", examples)]:
        with (tables / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    print(f"图表已保存至 {figures} 和 {tables}")


if __name__ == "__main__":
    main()
