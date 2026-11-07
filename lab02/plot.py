"""根据 results/ 中的训练记录画图并汇总表格。在 lab02 的上一级目录执行：

    python -m lab02.plot

输出到 lab02/report/figures/ 和 lab02/report/tables/：
- curves_<实验>.png      必做 1：损失、训练/验证/测试误差随 epoch 变化
- compare_<分组>.png     必做 2–6 与附加题：同组配置的曲线对比（多个种子画均值和标准差带）
- compare_summary.png    所有已完成配置在验证集选定轮次的验证/测试误差
- summary.csv / summary.md  各配置的最终指标（按验证误差选出的最佳轮次，多个种子取均值±标准差）
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .experiments import CURVE_RUNS, EXPERIMENTS, GROUPS, run_name

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 11

COLORS = ["#2364AA", "#C27012", "#A33E77", "#65752D", "#A68516"]
LINE_STYLES = ["-", "--", "-.", ":"]
MARKERS = ["o", "s", "^", "D"]
STYLES = {
    name: (COLORS[i % len(COLORS)], LINE_STYLES[i % 4], MARKERS[i % 4])
    for i, name in enumerate(EXPERIMENTS)
}

# (history 列名, 纵轴标题, 是否按百分数显示)
PANELS = [
    ("train_loss", "训练损失", False),
    ("train_error", "训练误差 (%)", True),
    ("val_error", "验证误差 (%)", True),
    ("test_error", "测试误差 (%)", True),
]


def parse_args():
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="lab02 画图与汇总")
    parser.add_argument("--results-dir", default=str(base_dir / "results"))
    parser.add_argument("--report-dir", default=str(base_dir / "report"))
    parser.add_argument("--curve-seed", type=int, default=42,
                        help="必做 1 的单次曲线使用的种子")
    return parser.parse_args()


def read_history(path):
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return {key: np.array([float(row[key]) for row in rows]) for key in rows[0]}


def find_runs(results_dir, experiment):
    """返回 [(种子, 历史, 摘要)]；只收录已完成（有 summary.json）的实验。"""
    runs = []
    for run_dir in sorted(results_dir.glob(f"{experiment}_s*")):
        suffix = run_dir.name[len(experiment) + 2:]
        if not suffix.isdigit() or not (run_dir / "summary.json").exists():
            continue
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        runs.append((int(suffix), read_history(run_dir / "history.csv"), summary))
    return runs


def scaled(values, percent):
    return values * 100 if percent else values


def draw_panels(axes, curves):
    """curves: [(实验名, 标签, [历史, ...])]。多个种子画均值线和 ±1 标准差带。"""
    for ax, (key, ylabel, percent) in zip(axes.flat, PANELS):
        for experiment, label, histories in curves:
            length = min(len(h[key]) for h in histories)
            data = np.stack([scaled(h[key][:length], percent) for h in histories])
            epochs = histories[0]["epoch"][:length]
            mean = data.mean(axis=0)
            color, linestyle, marker = STYLES[experiment]
            ax.plot(epochs, mean, label=label, linewidth=1.8, color=color,
                    linestyle=linestyle, marker=marker, markersize=3.5,
                    markevery=max(1, length // 8))
            if len(histories) > 1:
                std = data.std(axis=0)
                ax.fill_between(epochs, mean - std, mean + std, color=color,
                                alpha=0.18)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
        first = min(h["epoch"][0] for _, _, histories in curves for h in histories)
        last = max(h["epoch"][-1] for _, _, histories in curves for h in histories)
        ax.set_xlim(first, last)
        ax.set_xticks(sorted({first, last, *range(10, int(last), 10)}))
        ax.grid(alpha=0.3)


def plot_curves(results_dir, figure_dir, experiment, seed):
    runs = [r for r in find_runs(results_dir, experiment) if r[0] == seed]
    if not runs:
        return None
    label = EXPERIMENTS[experiment]["label"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    draw_panels(axes, [(experiment, label, [runs[0][1]])])
    fig.suptitle(f"LeNet（{label}）：损失与误差随 epoch 的变化（seed {seed}）")
    path = figure_dir / f"curves_{experiment}.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_group(results_dir, figure_dir, group):
    title, requirement, experiments = GROUPS[group]
    curves = []
    for experiment in experiments:
        runs = find_runs(results_dir, experiment)
        if runs:
            label = EXPERIMENTS[experiment]["label"]
            curves.append((experiment, f"{label}（n={len(runs)}）",
                           [r[1] for r in runs]))
    if len(curves) < 2:
        return None
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    draw_panels(axes, curves)
    axes[0, 0].legend(fontsize=10)
    fig.suptitle(f"{requirement}：{title}")
    path = figure_dir / f"compare_{group}.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def mean_std(values, percent=False):
    values = np.asarray(values, dtype=float) * (100 if percent else 1)
    return values.mean(), values.std()


def build_summary(results_dir):
    rows = []
    for experiment, spec in EXPERIMENTS.items():
        runs = find_runs(results_dir, experiment)
        if not runs:
            continue
        summaries = [r[2] for r in runs]
        histories = [r[1] for r in runs]
        val_mean, val_std = mean_std([s["best_val_error"] for s in summaries], True)
        test_mean, test_std = mean_std(
            [s["best_model_test_error"] for s in summaries], True
        )
        train_final = [h["train_error"][-1] for h in histories]
        train_best = [
            h["train_error"][np.flatnonzero(h["epoch"] == s["best_epoch"])[0]]
            for h, s in zip(histories, summaries)
        ]
        rows.append({
            "experiment": experiment,
            "label": spec["label"],
            "seeds": len(runs),
            "params": summaries[0]["num_params"],
            "best_epoch_mean": float(np.mean([s["best_epoch"] for s in summaries])),
            "best_train_error_pct": mean_std(train_best, True)[0],
            "final_train_error_pct": mean_std(train_final, True)[0],
            "final_val_error_pct": mean_std([h["val_error"][-1] for h in histories], True)[0],
            "final_test_error_pct": mean_std([h["test_error"][-1] for h in histories], True)[0],
            "val_error_pct": val_mean,
            "val_error_std": val_std if len(runs) > 1 else None,
            "test_error_pct": test_mean,
            "test_error_std": test_std if len(runs) > 1 else None,
            "epoch_seconds": float(np.mean([h["epoch_seconds"].mean()
                                            for h in histories])),
        })
    return rows


def write_summary(rows, table_dir):
    fields = list(rows[0])
    with (table_dir / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "| 配置 | 种子数 | 参数量 | 最佳轮次 | 最佳轮训练误差 (%) | 末轮训练误差 (%) | 最佳验证误差 (%) | 对应测试误差 (%) | 每轮耗时 (s) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        val = f"{row['val_error_pct']:.2f}"
        test = f"{row['test_error_pct']:.2f}"
        if row["seeds"] > 1:
            val += f" ± {row['val_error_std']:.2f}"
            test += f" ± {row['test_error_std']:.2f}"
        lines.append(
            f"| {row['label']} | {row['seeds']} | {row['params']:,} "
            f"| {row['best_epoch_mean']:.1f} "
            f"| {row['best_train_error_pct']:.2f} "
            f"| {row['final_train_error_pct']:.2f} "
            f"| {val} | {test} "
            f"| {row['epoch_seconds']:.1f} |"
        )
    lines += [
        "",
        "最佳轮次仅按验证误差选择，并列时保留较早轮次；对应测试误差来自同一轮模型。",
        "单种子不估计种子间标准差（CSV 中标准差留空）；多种子时显示均值 ± 种子间标准差。",
        "末轮训练误差单独列出，用于观察后期拟合；CSV 另含末轮验证/测试误差。",
        "每轮耗时包含训练和全部评估，不含保存；运行期间机器状态不同，不作严格速度排名。",
        "来源：../../results/ 下各 <配置>_s<种子>/ 的 config.json、history.csv 和 summary.json。",
    ]
    (table_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return "\n".join(lines)


def plot_summary(rows, figure_dir):
    ordered = sorted(rows, key=lambda row: row["val_error_pct"])
    labels = [row["label"] for row in ordered]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.5), sharey=True,
                             layout="constrained")
    limit = max(row[key] for row in rows
                for key in ["val_error_pct", "test_error_pct"]) * 1.16
    for ax, key, title in zip(axes, ["val_error_pct", "test_error_pct"],
                              ["最佳验证误差 (%)", "对应测试误差 (%)"]):
        bars = ax.barh(labels, [row[key] for row in ordered], color=COLORS[0],
                       height=0.65)
        ax.bar_label(bars, fmt="%.2f", padding=5)
        ax.set_xlim(0, limit)
        ax.set_xlabel(title)
        ax.grid(axis="x", alpha=0.25)
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    fig.suptitle("网络配置对比（按验证误差排序；测试结果取同一轮模型）")
    fig.supxlabel("单种子结果；无种子间不确定性估计" if all(row["seeds"] == 1 for row in rows)
                  else "各配置按种子取均值")
    path = figure_dir / "compare_summary.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def main():
    args = parse_args()
    results_dir = Path(args.results_dir)
    figure_dir = Path(args.report_dir) / "figures"
    table_dir = Path(args.report_dir) / "tables"
    figure_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    for experiment in CURVE_RUNS:
        path = plot_curves(results_dir, figure_dir, experiment, args.curve_seed)
        print(f"{experiment}: " + (str(path) if path else
              f"未找到已完成的 {run_name(experiment, args.curve_seed)}，跳过"))

    for group in GROUPS:
        path = plot_group(results_dir, figure_dir, group)
        print(f"{group}: " + (str(path) if path else "可用实验不足 2 个，跳过"))

    rows = build_summary(results_dir)
    if rows:
        print()
        print(write_summary(rows, table_dir))
        print(f"\n总览图已写入 {plot_summary(rows, figure_dir)}")
        print(f"\n表格已写入 {table_dir}")
    else:
        print("没有已完成的实验，未生成汇总表")


if __name__ == "__main__":
    main()
