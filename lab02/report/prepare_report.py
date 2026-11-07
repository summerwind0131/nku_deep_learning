"""从正式结果生成报告用矢量图和 LaTeX 表格，不启动训练。

在仓库根目录运行 python -m lab02.report.prepare_report。
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lab02.experiments import EXPERIMENTS, GROUPS
from lab02.plot import PANELS, STYLES

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent / "results"
FIGURES = ROOT / "figures" / "print"
TABLES = ROOT / "tables"


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "font.size": 9, "axes.unicode_minus": False,
        "pdf.fonttype": 42, "axes.titlesize": 9,
        "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    })
    runs = {}
    labels = {k: v["label"].replace("（基线）", "") for k, v in EXPERIMENTS.items()}
    labels.update(k3="卷积核 3×3", k7="卷积核 7×7", resnet="ResNet（窄版）")
    for name in EXPERIMENTS:
        directory = RESULTS / f"{name}_s42"
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        with (directory / "history.csv").open(encoding="utf-8", newline="") as f:
            history = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]
        assert [r["epoch"] for r in history] == list(range(1, 61)), name
        assert [config[k] for k in ("epochs", "batch_size", "seed", "split_seed", "lr",
                                    "precision", "optimizer", "weight_decay", "scheduler")] == [
            60, 64, 42, 42, .001, "fp32", "adam", 0., "none"], name
        assert all(np.isfinite(list(row.values())).all() for row in history), name
        best = min(history, key=lambda row: row["val_error"])
        assert best["epoch"] == summary["best_epoch"], name
        assert abs(best["val_error"] - summary["best_val_error"]) < 1e-12, name
        assert abs(best["test_error"] - summary["best_model_test_error"]) < 1e-12, name
        runs[name] = {"history": history, "best": best, "summary": summary, "config": config}

    def panels(names, filename):
        fig, axes = plt.subplots(2, 2, figsize=(6.65, 3.60))
        for ax, (key, ylabel, percent) in zip(axes.flat, PANELS):
            for name in names:
                h = runs[name]["history"]
                color, line, marker = STYLES[name]
                ax.plot([r["epoch"] for r in h],
                        [r[key] * (100 if percent else 1) for r in h],
                        color=color, linestyle=line, marker=marker, markersize=2.8,
                        markevery=8, linewidth=1.1, label=labels[name])
            ax.set(xlabel="训练轮次", ylabel=ylabel, xlim=(1, 60), ylim=(0, None))
            ax.set_xticks([1, 10, 20, 30, 40, 50, 60])
            ax.grid(alpha=.22)
        handles, legend_labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, legend_labels, loc="lower center", ncol=3,
                   frameon=False, fontsize=8.5, bbox_to_anchor=(.5, 0))
        fig.tight_layout(rect=(0, .10 if len(names) > 3 else .06, 1, 1), pad=.65)
        fig.savefig(FIGURES / filename)
        plt.close(fig)

    for name in ["sigmoid", "relu_bn"]:
        panels([name], f"curves_{name}.pdf")
    for group, (_, _, names) in GROUPS.items():
        panels(names, f"compare_{group}.pdf")

    ordered = sorted(runs, key=lambda name: runs[name]["best"]["val_error"])
    fig, axes = plt.subplots(1, 2, figsize=(6.65, 4.8), sharey=True)
    positions = np.arange(len(ordered))
    for ax, key, xlabel, color in zip(axes, ["val_error", "test_error"],
                                     ["最佳验证误差 (%)", "对应测试误差 (%)"],
                                     ["#2364AA", "#65752D"]):
        bars = ax.barh(positions, [runs[n]["best"][key] * 100 for n in ordered],
                       color=color, height=.65)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
        ax.set(xlim=(0, 12), xlabel=xlabel)
        ax.set_xticks([0, 3, 6, 9, 12])
        ax.grid(axis="x", alpha=.22)
        ax.set_axisbelow(True)
    axes[0].set_yticks(positions, [labels[n] for n in ordered])
    axes[0].invert_yaxis()
    fig.tight_layout(pad=.75, w_pad=1.4)
    fig.savefig(FIGURES / "compare_summary.pdf")
    plt.close(fig)

    def latex_label(name):
        return labels[name].replace("×", r"$\times$")

    def row(name, params=False, speed=False, final=False):
        run = runs[name]
        b, last = run["best"], run["history"][-1]
        fields = [latex_label(name)]
        if params:
            fields.append(f"{run['summary']['num_params']:,}")
        fields += [str(int(b["epoch"])), f"{b['val_error']*100:.2f}", f"{b['test_error']*100:.2f}"]
        if speed:
            fields.append(str(next(int(r["epoch"]) for r in run["history"] if r["val_error"] <= .1)))
        if final:
            fields += [f"{last[k]*100:.2f}" for k in ["train_error", "val_error", "test_error"]]
        return " & ".join(fields) + r" \\" + "\n"

    (TABLES / "all_results.tex").write_text("".join(row(n, params=True) for n in runs), encoding="utf-8")
    (TABLES / "final_results.tex").write_text("".join(row(n, final=True) for n in runs), encoding="utf-8")
    for group, (_, _, names) in GROUPS.items():
        (TABLES / f"{group}_rows.tex").write_text(
            "".join(row(n, params=group in ["kernel", "channels", "bonus"],
                        speed=group in ["activation", "batchnorm"]) for n in names), encoding="utf-8")
    with (TABLES / "summary.csv").open(encoding="utf-8", newline="") as f:
        existing = list(csv.DictReader(f))
    assert len(existing) == 14
    for r in existing:
        b = runs[r["experiment"]]["best"]
        assert abs(float(r["val_error_pct"]) - b["val_error"]*100) < 1e-10
        assert abs(float(r["test_error_pct"]) - b["test_error"]*100) < 1e-10
    print("已核对 14 组、840 轮记录、共同配置和最佳轮指标；生成 9 张矢量图及报告表格。")


if __name__ == "__main__":
    main()
