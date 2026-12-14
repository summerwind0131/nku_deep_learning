"""从正式结果生成实验三报告用矢量图和 LaTeX 表格，不启动训练。

在仓库根目录运行：
    python -m lab03.report.prepare_report
"""
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lab03.experiments import EXPERIMENTS, GROUPS
from lab03.plot import LINE_STYLES, MARKERS, PALETTE, PANELS

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent / "results"
FIGURES = ROOT / "figures" / "print"
TABLES = ROOT / "tables"

SHORT_LABELS = {
    "init_gaussian_001": "高斯 (σ=0.01)",
    "init_gaussian_01": "高斯 (σ=0.1)",
    "init_xavier": "Xavier 均匀",
    "init_he": "He 均匀（基线）",
    "bs_1": "s=1（纯随机）",
    "bs_16": "s=16",
    "bs_256": "s=256",
    "bs_1024": "s=1024",
    "bs_50000": "s=50000（全批量）",
    "sched_exp": "指数衰减 (γ=0.90)",
    "sched_piecewise": "分段 ([20,30], ×0.2)",
    "sched_poly": "多项式 (α=2.0)",
    "sched_linear": "线性衰减",
    "sched_cosine": "余弦衰减",
    "sched_warmup": "预热+固定 (5轮)",
    "sched_warmup_cosine": "预热+余弦 (SGD)",
    "adam_lr1e3": "Adam (lr=1e-3)",
    "adam_lr5e4": "Adam (lr=5e-4)",
    "sgd_mom09": "SGD+动量 (β=0.9)",
    "sgd_mom09_nesterov": "SGD+动量+Nesterov",
    "sgd_mom09_wd1e4": "SGD+动量 (wd=1e-4)",
    "sgd_mom09_wd1e3": "SGD+动量 (wd=1e-3)",
    "sgd_mom09_wd1e2": "SGD+动量 (wd=1e-2)",
    "adam_wd1e4": "Adam (wd=1e-4)",
    "adam_wd1e2": "Adam (wd=1e-2)",
    "adam_wd5e2": "Adam (wd=5e-2)",
    "adamw_wd1e4": "AdamW (wd=1e-4)",
    "adamw_wd1e2": "AdamW (wd=1e-2)",
    "adamw_wd5e2": "AdamW (wd=5e-2)",
}


def latex_escape(text):
    return (
        text.replace("×", r"$\times$")
        .replace("σ", r"$\sigma$")
        .replace("γ", r"$\gamma$")
        .replace("α", r"$\alpha$")
        .replace("β", r"$\beta$")
    )


def fmt_sci(val, plain_005=False):
    if val == 0:
        return "0"
    if plain_005 and abs(val - 0.05) < 1e-12:
        return "0.05"
    exp = int(math.floor(math.log10(abs(val))))
    mant = val / (10 ** exp)
    if abs(mant - 1.0) < 1e-9:
        return rf"$10^{{{exp}}}$"
    if abs(mant - round(mant)) < 1e-9:
        return rf"${int(round(mant))}\times 10^{{{exp}}}$"
    return rf"${mant:g}\times 10^{{{exp}}}$"


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "font.size": 8.5,
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "axes.titlesize": 8.8,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
    })

    runs = {}
    for name in EXPERIMENTS:
        directory = RESULTS / f"{name}_s42"
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        with (directory / "history.csv").open(encoding="utf-8", newline="") as f:
            history = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]
        expected_epochs = 10 if name == "bs_1" else 40
        assert [int(r["epoch"]) for r in history] == list(range(1, expected_epochs + 1)), name
        assert config["model"] == "lenet" and config["activation"] == "relu", name
        assert config["batch_norm"] is False and config["pooling"] == "avg", name
        assert config["seed"] == 42 and config["split_seed"] == 42, name
        assert config["precision"] == "fp32" and summary["num_params"] == 61706, name
        assert all(np.isfinite(list(row.values())).all() for row in history), name
        best = min(history, key=lambda row: row["val_error"])
        assert int(best["epoch"]) == summary["best_epoch"], name
        assert abs(best["val_error"] - summary["best_val_error"]) < 1e-12, name
        assert abs(best["test_error"] - summary["best_model_test_error"]) < 1e-12, name
        runs[name] = {"history": history, "best": best, "summary": summary, "config": config}

    def plot_line(ax, x, y, idx, label, linewidth=1.15, markersize=2.6):
        color = PALETTE[idx % len(PALETTE)]
        ax.plot(
            x, y,
            color=color,
            linestyle=LINE_STYLES[idx % len(LINE_STYLES)],
            marker=MARKERS[idx % len(MARKERS)],
            markersize=markersize,
            markevery=max(1, len(x) // 8),
            linewidth=linewidth,
            label=label,
        )
        return color

    def panels(names, filename, label_overrides=None, height_scale=1.0):
        overrides = label_overrides or {}
        n = len(names)
        ncol = 3 if n <= 6 else 4
        rows_legend = math.ceil(n / ncol)
        fig_h = (3.45 if rows_legend == 1 else (3.70 if rows_legend == 2 else 3.90)) * height_scale
        bottom_margin = 0.085 if rows_legend == 1 else (0.14 if rows_legend == 2 else 0.175)

        fig, axes = plt.subplots(2, 2, figsize=(6.65, fig_h))
        for ax, (key, ylabel, percent) in zip(axes.flat, PANELS):
            for idx, name in enumerate(names):
                h = runs[name]["history"]
                lbl = overrides.get(name, SHORT_LABELS[name])
                plot_line(
                    ax,
                    [r["epoch"] for r in h],
                    [r[key] * (100.0 if percent else 1.0) for r in h],
                    idx, lbl,
                )
            ax.set(xlabel="训练轮次", ylabel=ylabel, xlim=(1, 40), ylim=(0, None))
            ax.set_xticks([1, 10, 20, 30, 40])
            ax.grid(alpha=0.22)
        handles, legend_labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(
            handles, legend_labels, loc="lower center", ncol=ncol,
            frameon=False, fontsize=7.6 if n > 6 else 8.0,
            columnspacing=1.0, handlelength=2.0, bbox_to_anchor=(0.5, 0.0),
        )
        fig.tight_layout(rect=(0, bottom_margin, 1, 1), pad=0.55)
        fig.savefig(FIGURES / filename)
        plt.close(fig)

    # 7 comparison groups
    panels(GROUPS["init"][2], "compare_init.pdf")
    panels(GROUPS["batch_size"][2], "compare_batch_size.pdf",
           label_overrides={"init_he": "s=64（基线）"})
    panels(GROUPS["scheduler"][2], "compare_scheduler.pdf",
           label_overrides={"init_he": "固定学习率（基线）"})
    panels(GROUPS["adam"][2], "compare_adam.pdf")
    panels(GROUPS["momentum_nesterov"][2], "compare_momentum_nesterov.pdf")
    panels(GROUPS["sgd_wd"][2], "compare_sgd_wd.pdf",
           label_overrides={"sgd_mom09": "SGD+动量 (wd=0)"})
    panels(GROUPS["adam_vs_adamw"][2], "compare_adam_vs_adamw.pdf",
           label_overrides={"adam_lr1e3": "Adam (wd=0)"}, height_scale=0.95)

    # 同一批实验按累计训练时间比较，右图放大四种小批量的低损失区间。
    fig, axes = plt.subplots(1, 2, figsize=(6.65, 3.05))
    for idx, name in enumerate(GROUPS["batch_size"][2]):
        h = runs[name]["history"]
        for ax in axes:
            plot_line(ax, [r["cum_train_seconds"] for r in h], [r["train_loss"] for r in h],
                      idx, f"s={runs[name]['config']['batch_size']}")
    for ax, title, upper in zip(axes, ["全部批量", "低损失区间放大"], [3.4, 0.55]):
        ax.set(title=title, xlabel="累计纯训练时间 (s)", ylabel="训练损失",
               xscale="log", ylim=(0, upper))
        ax.grid(alpha=0.22)
    axes[1].set_xlim(2, 500)
    axes[1].axhline(0.3, color="#777777", linewidth=0.8, linestyle="--")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=6,
               columnspacing=1.2, handlelength=2, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.12, 1, 1), pad=0.65)
    fig.savefig(FIGURES / "special_batch_size_time.pdf")
    plt.close(fig)

    # 从逐轮记录取实际学习率，沿用对照曲线的颜色与线型。
    fig, axes = plt.subplots(1, 2, figsize=(6.65, 3.1), sharey=True)
    names = GROUPS["scheduler"][2]
    lines = {}
    for ax, title, indices in zip(axes, ["固定与衰减", "预热的影响"], [range(6), (0, 5, 6, 7)]):
        for idx in indices:
            name = names[idx]
            h = runs[name]["history"]
            label = "固定学习率" if idx == 0 else SHORT_LABELS[name]
            plot_line(ax, [r["epoch"] for r in h], [r["lr"] for r in h], idx, label)
            lines[label] = ax.lines[-1]
        ax.set(title=title, xlabel="训练轮次", xlim=(1, 40), ylim=(0, 0.054))
        ax.set_xticks([1, 5, 10, 20, 30, 40])
        ax.grid(alpha=0.22)
    axes[0].set_ylabel("学习率")
    fig.legend(lines.values(), lines.keys(), loc="lower center", ncol=4,
               columnspacing=1, handlelength=2, frameon=False, fontsize=7.6)
    fig.tight_layout(rect=(0, 0.19, 1, 1), pad=0.65)
    fig.savefig(FIGURES / "special_lr_schedules.pdf")
    plt.close(fig)

    # 分面展示权重范数，同一衰减率在三个子图中使用相同标记。
    fig, axes = plt.subplots(1, 3, figsize=(6.65, 2.85), sharey=True)
    levels = [0, 1e-4, 1e-3, 1e-2, 5e-2]
    lines = {}
    for ax, title, names in zip(axes, ["SGD + 动量", "Adam", "AdamW"], [
        GROUPS["sgd_wd"][2], ["adam_lr1e3", "adam_wd1e4", "adam_wd1e2", "adam_wd5e2"],
        ["adam_lr1e3", "adamw_wd1e4", "adamw_wd1e2", "adamw_wd5e2"],
    ]):
        for name in names:
            run = runs[name]
            wd = run["config"]["weight_decay"]
            norms = [run["summary"]["init_weight_l2_norm"]] + [r["weight_l2_norm"] for r in run["history"]]
            plot_line(ax, range(len(norms)), norms, levels.index(wd), f"λ={wd:g}")
            lines[wd] = ax.lines[-1]
        ax.set(title=title, xlabel="训练轮次", xlim=(0, 40), ylim=(0, 50))
        ax.set_xticks([0, 10, 20, 30, 40])
        ax.grid(alpha=0.22)
    axes[0].set_ylabel(r"权重范数 $\|W\|_2$")
    fig.legend(handles=list(lines.values()), loc="lower center", ncol=5,
               columnspacing=1.2, handlelength=2, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.12, 1, 1), pad=0.65)
    fig.savefig(FIGURES / "special_weight_decay_adamw.pdf")
    plt.close(fig)

    # Summary horizontal bar chart (all 29 runs)
    ordered = sorted(runs, key=lambda n: runs[n]["best"]["val_error"])
    fig, axes = plt.subplots(1, 2, figsize=(6.65, 5.75), sharey=True)
    positions = np.arange(len(ordered))
    for ax, key, xlabel, color in zip(
        axes,
        ["val_error", "test_error"],
        ["最佳验证误差 (%)", "对应测试误差 (%)"],
        ["#2364AA", "#65752D"],
    ):
        bars = ax.barh(positions, [runs[n]["best"][key] * 100.0 for n in ordered],
                       color=color, height=0.68)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=7.0)
        ax.set(xlim=(0, 40), xlabel=xlabel)
        ax.set_xticks([0, 10, 20, 30, 40])
        ax.grid(axis="x", alpha=0.22)
        ax.set_axisbelow(True)
    axes[0].set_yticks(positions, [SHORT_LABELS[n] for n in ordered])
    axes[0].tick_params(axis="y", labelsize=7.4)
    axes[0].invert_yaxis()
    fig.tight_layout(pad=0.60, w_pad=1.2)
    fig.savefig(FIGURES / "compare_summary.pdf")
    plt.close(fig)

    # -------- Generate LaTeX table fragments --------
    def t10_str(name):
        t = next((int(r["epoch"]) for r in runs[name]["history"] if r["val_error"] <= 0.10), None)
        return str(t) if t is not None else "--"

    def write_rows(filename, lines):
        (TABLES / filename).write_text("".join(lines), encoding="utf-8")

    # 1. Init rows
    init_lines = []
    for n in GROUPS["init"][2]:
        r = runs[n]
        b, sm = r["best"], r["summary"]
        init_lines.append(
            f"{latex_escape(SHORT_LABELS[n])} & {sm['init_weight_l2_norm']:.2f} & "
            f"{int(b['epoch'])} & {b['val_error']*100:.2f} & {b['test_error']*100:.2f} & {t10_str(n)} \\\\\n"
        )
    write_rows("init_rows.tex", init_lines)

    # 2. Batch size rows
    bs_lines = []
    for n in GROUPS["batch_size"][2]:
        r = runs[n]
        b, cfg, h = r["best"], r["config"], r["history"]
        lbl = "s=64（基线）" if n == "init_he" else SHORT_LABELS[n]
        steps = math.ceil(50000 / cfg["batch_size"])
        avg_s = float(np.mean([row["train_seconds"] for row in h]))
        bs_lines.append(
            f"{latex_escape(lbl)} & {steps:,} & {avg_s:.2f} & "
            f"{int(b['epoch'])} & {b['val_error']*100:.2f} & {b['test_error']*100:.2f} \\\\\n"
        )
    write_rows("batch_size_rows.tex", bs_lines)

    # 3. Scheduler rows
    sched_lines = []
    for n in GROUPS["scheduler"][2]:
        r = runs[n]
        b, h = r["best"], r["history"]
        lbl = "固定学习率（基线）" if n == "init_he" else SHORT_LABELS[n]
        lr40 = h[-1]["lr"]
        late_std = float(np.std([row["val_error"] * 100.0 for row in h[30:]]))
        sched_lines.append(
            f"{latex_escape(lbl)} & {lr40:.5f} & {int(b['epoch'])} & "
            f"{b['val_error']*100:.2f} & {b['test_error']*100:.2f} & {late_std:.2f} \\\\\n"
        )
    write_rows("scheduler_rows.tex", sched_lines)

    # 4. Adam vs SGD rows
    adam_lines = []
    for n in GROUPS["adam"][2]:
        r = runs[n]
        b, cfg = r["best"], r["config"]
        adam_lines.append(
            f"{latex_escape(SHORT_LABELS[n])} & {fmt_sci(cfg['lr'], plain_005=True)} & {int(b['epoch'])} & "
            f"{b['train_error']*100:.2f} & {b['val_error']*100:.2f} & {b['test_error']*100:.2f} & {t10_str(n)} \\\\\n"
        )
    write_rows("adam_rows.tex", adam_lines)

    # 5. Momentum & Nesterov rows
    mom_lines = []
    for n in GROUPS["momentum_nesterov"][2]:
        r = runs[n]
        b, last = r["best"], r["history"][-1]
        mom_lines.append(
            f"{latex_escape(SHORT_LABELS[n])} & {int(b['epoch'])} & {b['train_error']*100:.2f} & "
            f"{b['val_error']*100:.2f} & {b['test_error']*100:.2f} & {last['weight_l2_norm']:.2f} & {t10_str(n)} \\\\\n"
        )
    write_rows("momentum_nesterov_rows.tex", mom_lines)

    # 6. SGD+Momentum weight decay rows
    swd_lines = []
    for n in GROUPS["sgd_wd"][2]:
        r = runs[n]
        b, cfg, last = r["best"], r["config"], r["history"][-1]
        swd_lines.append(
            f"{fmt_sci(cfg['weight_decay'])} & {t10_str(n)} & {int(b['epoch'])} & "
            f"{b['train_error']*100:.2f} & {b['val_error']*100:.2f} & {b['test_error']*100:.2f} & "
            f"{last['weight_l2_norm']:.2f} \\\\\n"
        )
    write_rows("sgd_wd_rows.tex", swd_lines)

    # 7. Adam vs AdamW rows
    aw_lines = []
    for n in GROUPS["adam_vs_adamw"][2]:
        r = runs[n]
        b, cfg, last = r["best"], r["config"], r["history"][-1]
        opt_str = "AdamW" if cfg["optimizer"] == "adamw" else "Adam"
        aw_lines.append(
            f"{opt_str} & {fmt_sci(cfg['weight_decay'])} & {int(b['epoch'])} & {b['train_error']*100:.2f} & "
            f"{b['val_error']*100:.2f} & {b['test_error']*100:.2f} & {last['weight_l2_norm']:.2f} \\\\\n"
        )
    write_rows("adam_vs_adamw_rows.tex", aw_lines)

    # 8. All 29 results table
    opt_names = {
        ("sgd", 0.0, False): "SGD",
        ("sgd", 0.9, False): "SGD+Mom",
        ("sgd", 0.9, True): "SGD+NAG",
        ("adam", 0.0, False): "Adam",
        ("adamw", 0.0, False): "AdamW",
    }
    sched_short = {
        "constant": "固定",
        "exponential": "指数",
        "piecewise": "分段",
        "polynomial": "多项式",
        "linear": "线性",
        "cosine": "余弦",
        "warmup": "预热",
        "warmup_cosine": "预热+余弦",
    }
    all_lines = []
    final_lines = []
    for idx, n in enumerate(EXPERIMENTS):
        r = runs[n]
        b, cfg, last = r["best"], r["config"], r["history"][-1]
        opt_tag = opt_names[(cfg["optimizer"], float(cfg["momentum"]), bool(cfg["nesterov"]))]
        all_lines.append(
            f"{latex_escape(SHORT_LABELS[n])} & {opt_tag} & {cfg['batch_size']:,} & "
            f"{fmt_sci(cfg['lr'], plain_005=True)} & {sched_short[cfg['scheduler']]} & {fmt_sci(cfg['weight_decay'])} & "
            f"{int(b['epoch'])} & {b['val_error']*100:.2f} & {b['test_error']*100:.2f} \\\\\n"
        )
        final_lines.append(
            f"{latex_escape(SHORT_LABELS[n])} & {int(b['epoch'])} & {b['val_error']*100:.2f} & "
            f"{b['test_error']*100:.2f} & {last['train_error']*100:.2f} & "
            f"{last['val_error']*100:.2f} & {last['test_error']*100:.2f} & {last['weight_l2_norm']:.2f} \\\\\n"
        )
        if n in ("init_he", "bs_50000", "sched_warmup_cosine", "adam_lr5e4", "sgd_mom09_wd1e2"):
            all_lines.append(r"\midrule" + "\n")
    write_rows("all_results.tex", all_lines)
    write_rows("final_results.tex", final_lines)

    # Cross-check summary.csv if present
    summary_csv = TABLES / "summary.csv"
    if summary_csv.exists():
        with summary_csv.open(encoding="utf-8", newline="") as f:
            existing = list(csv.DictReader(f))
        assert len(existing) == 29
        for row in existing:
            b = runs[row["experiment"]]["best"]
            assert abs(float(row["val_error_pct"]) - b["val_error"] * 100.0) < 1e-10
            assert abs(float(row["test_error_pct"]) - b["test_error"] * 100.0) < 1e-10

    total_epochs = sum(len(r["history"]) for r in runs.values())
    print(f"已核对 {len(runs)} 组、{total_epochs} 轮记录、共同配置和最佳轮指标；生成 11 张矢量图及 9 份报告表格。")


if __name__ == "__main__":
    main()
