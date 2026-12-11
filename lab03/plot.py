"""根据 results/ 中的训练记录画图并汇总表格。在 lab03 上一级目录执行：

    python -m lab03.plot
    python -m lab03.plot --all-curves
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .experiments import BONUS_ONLY, CURVE_RUNS, EXPERIMENTS, GROUPS, resolve_config, run_name
from .schedulers import compute_lr_schedule

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 10.5

PALETTE = ["#1f77b4", "#d95f02", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf"]
LINE_STYLES = ["-", "--", "-.", ":", "-", "--", "-.", ":"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
PANELS = [
    ("train_loss", "训练损失", False),
    ("train_error", "训练误差 (%)", True),
    ("val_error", "验证误差 (%)", True),
    ("test_error", "测试误差 (%)", True),
]


def parse_args():
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="lab03 画图与汇总")
    parser.add_argument("--results-dir", default=str(base_dir / "results"))
    parser.add_argument("--report-dir", default=str(base_dir / "report"))
    parser.add_argument("--curve-seed", type=int, default=42)
    parser.add_argument("--all-curves", action="store_true")
    return parser.parse_args()


def read_history(path):
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return {key: np.array([float(row[key]) for row in rows]) for key in rows[0]}


def find_runs(results_dir, experiment):
    """返回 [(种子, history, summary, config)]；只收录已完成实验。"""
    if not results_dir.exists():
        return []
    runs = []
    for run_dir in sorted(results_dir.glob(f"{experiment}_s*")):
        suffix = run_dir.name[len(experiment) + 2:]
        if not suffix.isdigit() or not (run_dir / "summary.json").exists():
            continue
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        runs.append((int(suffix), read_history(run_dir / "history.csv"), summary, config))
    return runs


def _plot_line(ax, x, y, idx, label, linewidth=1.7, markersize=3.3):
    color = PALETTE[idx % len(PALETTE)]
    ax.plot(
        x, y, label=label, color=color, linewidth=linewidth,
        linestyle=LINE_STYLES[idx % len(LINE_STYLES)],
        marker=MARKERS[idx % len(MARKERS)], markersize=markersize,
        markevery=max(1, len(x) // 8),
    )
    return color


def _mean_finite(stack):
    with np.errstate(invalid="ignore"):
        mask = np.isfinite(stack)
        count = mask.sum(axis=0)
        safe = np.where(mask, stack, 0.0)
        mean = np.where(count > 0, safe.sum(axis=0) / np.maximum(count, 1), np.nan)
        diff = np.where(mask, stack - mean, 0.0)
        std = np.where(count > 1, np.sqrt((diff ** 2).sum(axis=0) / np.maximum(count, 1)), 0.0)
    return mean, std


def draw_panels(axes, curves):
    first = min(float(h["epoch"][0]) for _, hs in curves for h in hs)
    last = max(float(h["epoch"][-1]) for _, hs in curves for h in hs)
    step = 10 if last > 30 else 5
    xticks = sorted({int(first), int(last), *range(step, int(last), step)})

    for ax, (key, ylabel, percent) in zip(axes.flat, PANELS):
        peaks = []
        for idx, (label, histories) in enumerate(curves):
            length = min(len(h[key]) for h in histories)
            scale = 100.0 if percent else 1.0
            mean, std = _mean_finite(np.stack([h[key][:length] * scale for h in histories]))
            finite = mean[np.isfinite(mean)]
            if finite.size:
                peaks.append(float(np.max(finite)))
            color = _plot_line(ax, histories[0]["epoch"][:length], mean, idx, label)
            if len(histories) > 1 and np.any(np.isfinite(mean)):
                ax.fill_between(histories[0]["epoch"][:length], mean - std, mean + std,
                                color=color, alpha=0.16)
        ax.set(xlabel="Epoch", ylabel=ylabel, xlim=(first, last))
        ax.set_ylim(bottom=0)
        if not percent and peaks and max(peaks) > 12.0 and np.median(peaks) < 5.0:
            ax.set_ylim(0, max(3.5, float(np.median(peaks)) * 1.3))
        ax.set_xticks(xticks)
        ax.grid(alpha=0.28)


def plot_single_curve(results_dir, figure_dir, experiment, seed):
    runs = [r for r in find_runs(results_dir, experiment) if r[0] == seed]
    if not runs:
        return None
    label = EXPERIMENTS[experiment]["label"]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), layout="constrained")
    draw_panels(axes, [(label, [runs[0][1]])])
    axes[0, 0].legend(fontsize=9.5)
    fig.suptitle(f"LeNet（{label}）：损失与误差随 Epoch 变化（seed {seed}）")
    path = figure_dir / f"curves_{experiment}.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_group(results_dir, figure_dir, group):
    title, requirement, experiments = GROUPS[group]
    curves = []
    for exp in experiments:
        runs = find_runs(results_dir, exp)
        if runs:
            lbl = EXPERIMENTS[exp]["label"] + (f" (n={len(runs)})" if len(runs) > 1 else "")
            curves.append((lbl, [r[1] for r in runs]))
    if len(curves) < 2:
        return None
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), layout="constrained")
    draw_panels(axes, curves)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center",
               ncol=min(4, max(2, (len(curves) + 1) // 2)), frameon=False, fontsize=9.5)
    fig.suptitle(f"{requirement}：{title}")
    path = figure_dir / f"compare_{group}.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_batch_size_time(results_dir, figure_dir):
    """复现 11.5.4 节最后一个图：不同批量大小的轮次/时间收敛曲线与耗时权衡。"""
    items = [(e, EXPERIMENTS[e]["label"], find_runs(results_dir, e)) for e in GROUPS["batch_size"][2]]
    items = [(e, lbl, r) for e, lbl, r in items if r]
    if len(items) < 2:
        return None

    fig, (ax_ep, ax_tm, ax_tr) = plt.subplots(1, 3, figsize=(16.0, 4.9), layout="constrained")
    tx, ty, tlbls, tcols = [], [], [], []
    for idx, (_, label, runs) in enumerate(items):
        _, hist, summary, cfg = runs[0]
        color = _plot_line(ax_ep, hist["epoch"], hist["train_loss"], idx, label)
        _plot_line(ax_tm, hist["cum_train_seconds"], hist["train_loss"], idx, label)
        tx.append(float(np.mean(hist["train_seconds"])))
        ty.append(float(summary["best_model_test_error"] * 100.0))
        tlbls.append(f"s={cfg['batch_size']}")
        tcols.append(color)

    ax_ep.set(title="训练损失 vs Epoch", xlabel="Epoch", ylabel="训练损失")
    ax_ep.set_ylim(bottom=0)
    ax_ep.grid(alpha=0.28)

    ax_tm.set(title="训练损失 vs 累计训练时间（11.5.4 节）",
              xlabel="累计纯训练时间 (s, 对数轴)", ylabel="训练损失", xscale="log")
    ax_tm.set_ylim(bottom=0)
    ax_tm.grid(True, which="both", alpha=0.25)

    ax_tr.plot(tx, ty, color="#888888", linestyle="--", linewidth=1.1, zorder=1)
    for idx, (x, y, txt, c) in enumerate(zip(tx, ty, tlbls, tcols)):
        ax_tr.scatter([x], [y], color=c, s=70, zorder=3)
        ax_tr.annotate(txt, (x, y), textcoords="offset points",
                       xytext=(0, 8 if idx % 2 == 0 else -14), ha="center", fontsize=8.5)
    ax_tr.set(title="计算开销与最佳测试误差权衡",
              xlabel="每轮纯训练耗时 (s/epoch, 对数轴)", ylabel="最佳测试误差 (%)", xscale="log")
    ax_tr.margins(x=0.18)
    ax_tr.set_ylim(0, max(ty, default=10.0) * 1.2)
    ax_tr.grid(True, which="both", alpha=0.25)

    handles, labels = ax_ep.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(items), frameon=False, fontsize=9.5)
    fig.suptitle("批量大小 s 对收敛速度与硬件并行效率的影响（朴素 SGD + He 初始化）")
    path = figure_dir / "special_batch_size_time.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_lr_schedules(figure_dir):
    """复现 11.11.3 节 8 种学习率调度曲线（40 轮，η_0 = 0.05）。"""
    panels = [
        ("基础衰减策略（11.11.3 节）",
         ["init_he", "sched_exp", "sched_piecewise", "sched_poly", "sched_linear", "sched_cosine"]),
        ("预热（Warmup）策略对比",
         ["init_he", "sched_cosine", "sched_warmup", "sched_warmup_cosine"]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), sharey=True, layout="constrained")
    for ax, (title, exp_list) in zip(axes, panels):
        for idx, exp in enumerate(exp_list):
            lrs = compute_lr_schedule(resolve_config(exp))
            label = "固定学习率" if exp == "init_he" else EXPERIMENTS[exp]["label"]
            _plot_line(ax, np.arange(1, len(lrs) + 1), lrs, idx, label)
        ax.set(title=title, xlabel="Epoch", ylabel="学习率 η_t", xlim=(1, 40), ylim=(0, 0.055))
        ax.set_xticks([1, 5, 10, 15, 20, 25, 30, 35, 40])
        ax.grid(alpha=0.28)
        ax.legend(fontsize=9, loc="upper right")

    fig.suptitle("实验三 11.11.3 节学习率调度策略曲线（40 轮，峰值学习率 η_0=0.05）")
    path = figure_dir / "special_lr_schedules.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_weight_decay_comparison(results_dir, figure_dir):
    """附加题 1 & 2：不同权重衰减率下的权重 L2 范数与测试误差对比。"""
    adam_specs = [
        ("adam_lr1e3", "Adam (wd=0)"), ("adam_wd1e4", "Adam (wd=1e-4)"),
        ("adamw_wd1e4", "AdamW (wd=1e-4)"), ("adam_wd1e2", "Adam (wd=1e-2)"),
        ("adamw_wd1e2", "AdamW (wd=1e-2)"), ("adam_wd5e2", "Adam (wd=5e-2)"),
        ("adamw_wd5e2", "AdamW (wd=5e-2)"),
    ]
    sgd_specs = [
        ("sgd_mom09", "SGD+Mom (wd=0)"), ("sgd_mom09_wd1e4", "SGD+Mom (wd=1e-4)"),
        ("sgd_mom09_wd1e3", "SGD+Mom (wd=1e-3)"), ("sgd_mom09_wd1e2", "SGD+Mom (wd=1e-2)"),
    ]
    adam_runs = [(e, lbl, r[0]) for e, lbl in adam_specs if (r := find_runs(results_dir, e))]
    sgd_runs = [(e, lbl, r[0]) for e, lbl in sgd_specs if (r := find_runs(results_dir, e))]
    if len(adam_runs) < 2 and len(sgd_runs) < 2:
        return None

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.6), layout="constrained")
    ax_norm, ax_test, ax_bar, ax_sgd = axes.flat

    if len(adam_runs) >= 2:
        lookup = {e: run for e, _, run in adam_runs}
        for idx, (_, label, (_, hist, _, _)) in enumerate(adam_runs):
            _plot_line(ax_norm, hist["epoch"], hist["weight_l2_norm"], idx, label, linewidth=1.6, markersize=3.0)
            _plot_line(ax_test, hist["epoch"], hist["test_error"] * 100.0, idx, label, linewidth=1.6, markersize=3.0)
        ax_norm.set(title="Adam vs AdamW：权重 L2 范数 ||W||_2 演化", xlabel="Epoch", ylabel="||W||_2")
        ax_norm.set_ylim(bottom=0)
        ax_norm.grid(alpha=0.28)
        ax_norm.legend(fontsize=8.5, ncol=2)

        ax_test.set(title="Adam vs AdamW：测试误差变化", xlabel="Epoch", ylabel="测试误差 (%)")
        ax_test.set_ylim(bottom=0)
        ax_test.grid(alpha=0.28)

        levels = [("0", "adam_lr1e3", "adam_lr1e3"), ("1e-4", "adam_wd1e4", "adamw_wd1e4"),
                  ("1e-2", "adam_wd1e2", "adamw_wd1e2"), ("5e-2", "adam_wd5e2", "adamw_wd5e2")]
        avail = [
            (lbl,
             lookup[a][2]["best_model_test_error"] * 100.0 if a in lookup else np.nan,
             lookup[aw][2]["best_model_test_error"] * 100.0 if aw in lookup else np.nan)
            for lbl, a, aw in levels if a in lookup or aw in lookup
        ]
        x, w = np.arange(len(avail)), 0.36
        b1 = ax_bar.bar(x - w / 2, [v[1] for v in avail], w, label="Adam（耦合 L2）", color=PALETTE[0])
        b2 = ax_bar.bar(x + w / 2, [v[2] for v in avail], w, label="AdamW（解耦权重衰减）", color=PALETTE[1])
        ax_bar.bar_label(b1, fmt="%.2f", padding=3, fontsize=8.5)
        ax_bar.bar_label(b2, fmt="%.2f", padding=3, fontsize=8.5)
        ax_bar.set_xticks(x, [f"wd={v[0]}" for v in avail])
        ax_bar.set(title="不同 wd 下 Adam 与 AdamW 的最佳测试误差", ylabel="最佳测试误差 (%)")
        ax_bar.set_ylim(0, max([v for _, a, b in avail for v in (a, b) if np.isfinite(v)], default=15) * 1.2)
        ax_bar.grid(axis="y", alpha=0.25)
        ax_bar.legend(fontsize=9)
    else:
        for ax in (ax_norm, ax_test, ax_bar):
            ax.set_visible(False)

    if len(sgd_runs) >= 2:
        for idx, (_, label, (_, hist, summary, _)) in enumerate(sgd_runs):
            lbl = f"{label} (test={summary['best_model_test_error']*100:.2f}%)"
            _plot_line(ax_sgd, hist["epoch"], hist["weight_l2_norm"], idx, lbl, linewidth=1.6, markersize=3.2)
        ax_sgd.set(title="SGD + 动量法：权重 L2 范数 ||W||_2 随 wd 变化", xlabel="Epoch", ylabel="||W||_2")
        ax_sgd.set_ylim(bottom=0)
        ax_sgd.grid(alpha=0.28)
        ax_sgd.legend(fontsize=8.5)
    else:
        ax_sgd.set_visible(False)

    fig.suptitle("附加题 1 & 2：权重衰减机制对比（权重范数与泛化效果）")
    path = figure_dir / "special_weight_decay_adamw.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def mean_std(values, percent=False):
    arr = np.asarray(values, dtype=float) * (100.0 if percent else 1.0)
    return float(arr.mean()), float(arr.std())


def build_summary(results_dir):
    rows = []
    bonus_set = set(BONUS_ONLY)
    for experiment, spec in EXPERIMENTS.items():
        runs = find_runs(results_dir, experiment)
        if not runs:
            continue
        summaries, histories, cfg = [r[2] for r in runs], [r[1] for r in runs], runs[0][3]
        val_m, val_s = mean_std([s["best_val_error"] for s in summaries], True)
        test_m, test_s = mean_std([s["best_model_test_error"] for s in summaries], True)
        train_best = [
            h["train_error"][np.flatnonzero(h["epoch"] == s["best_epoch"])[0]]
            for h, s in zip(histories, summaries)
        ]
        opt = cfg["optimizer"].upper()
        if cfg["optimizer"] == "sgd" and cfg["momentum"] > 0:
            opt += f"+Mom({cfg['momentum']})" + ("+NAG" if cfg.get("nesterov") else "")
        rows.append({
            "experiment": experiment, "label": spec["label"],
            "tier": "bonus" if experiment in bonus_set else "main",
            "seeds": len(runs), "optimizer": opt,
            "init": cfg["init"] + (f"({cfg['init_std']})" if cfg["init"] == "gaussian" else ""),
            "batch_size": cfg["batch_size"], "lr": cfg["lr"],
            "scheduler": cfg["scheduler"], "weight_decay": cfg["weight_decay"], "epochs": cfg["epochs"],
            "best_epoch_mean": float(np.mean([s["best_epoch"] for s in summaries])),
            "best_train_error_pct": mean_std(train_best, True)[0],
            "final_train_error_pct": mean_std([h["train_error"][-1] for h in histories], True)[0],
            "val_error_pct": val_m, "val_error_std": val_s if len(runs) > 1 else None,
            "test_error_pct": test_m, "test_error_std": test_s if len(runs) > 1 else None,
            "final_test_error_pct": mean_std([h["test_error"][-1] for h in histories], True)[0],
            "final_weight_l2_norm": float(np.mean([h["weight_l2_norm"][-1] for h in histories])),
            "train_seconds_per_epoch": float(np.mean([h["train_seconds"].mean() for h in histories])),
            "total_train_seconds": float(np.mean([s["total_train_seconds"] for s in summaries])),
        })
    return rows


def write_summary(rows, table_dir):
    with (table_dir / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "| 配置 | 优化器 | 初始化 | 批大小 | 峰值lr | 调度 | wd | 最佳轮次 | 最佳轮训练误差(%) | 最佳验证误差(%) | 对应测试误差(%) | 末轮||W|| | 总训练耗时(s) |",
        "|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        val = f"{r['val_error_pct']:.2f}" + (f" ± {r['val_error_std']:.2f}" if r["seeds"] > 1 else "")
        test = f"{r['test_error_pct']:.2f}" + (f" ± {r['test_error_std']:.2f}" if r["seeds"] > 1 else "")
        lines.append(
            f"| {r['label']} | {r['optimizer']} | {r['init']} | {r['batch_size']} "
            f"| {r['lr']:.4g} | {r['scheduler']} | {r['weight_decay']:.4g} "
            f"| {r['best_epoch_mean']:.1f} | {r['best_train_error_pct']:.2f} "
            f"| {val} | {test} | {r['final_weight_l2_norm']:.2f} | {r['total_train_seconds']:.1f} |"
        )
    lines += [
        "",
        "最佳轮次仅按验证误差选择，并列时保留较早轮次；对应测试误差来自同一轮模型。",
        "所有对比默认在无 BN 的 ReLU + AvgPool LeNet 上进行（兼容 s=1 且突出初始化与优化器差异）。",
    ]
    (table_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return "\n".join(lines)


def plot_summary(rows, figure_dir):
    ordered = sorted(rows, key=lambda row: row["val_error_pct"])
    labels = [row["label"] for row in ordered]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, max(5.5, 0.34 * len(ordered) + 1.8)),
                             sharey=True, layout="constrained")
    limit = min(100.0, max(10.0, max(r[k] for r in rows for k in ("val_error_pct", "test_error_pct")) * 1.18))
    for ax, key, title, color in zip(
        axes, ["val_error_pct", "test_error_pct"], ["最佳验证误差 (%)", "对应测试误差 (%)"], [PALETTE[0], PALETTE[2]]
    ):
        bars = ax.barh(labels, [row[key] for row in ordered], color=color, height=0.68)
        ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=8.5)
        ax.set(xlim=(0, limit), xlabel=title)
        ax.grid(axis="x", alpha=0.25)
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    fig.suptitle("实验三全部已完成配置对比（按验证误差排序）")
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

    print(f"lr_schedules: {plot_lr_schedules(figure_dir)}")
    for exp in (list(EXPERIMENTS) if args.all_curves else CURVE_RUNS):
        path = plot_single_curve(results_dir, figure_dir, exp, args.curve_seed)
        if path or not args.all_curves:
            print(f"{exp}: {path or f'未找到已完成的 {run_name(exp, args.curve_seed)}，跳过'}")

    for group in GROUPS:
        path = plot_group(results_dir, figure_dir, group)
        print(f"group[{group}]: {path or '可用实验不足 2 个，跳过'}")

    print(f"batch_size_time: {plot_batch_size_time(results_dir, figure_dir) or '可用批量实验不足 2 个，跳过'}")
    print(f"weight_decay_adamw: {plot_weight_decay_comparison(results_dir, figure_dir) or '可用权重衰减实验不足 2 个，跳过'}")

    rows = build_summary(results_dir)
    if rows:
        print("\n" + write_summary(rows, table_dir))
        print(f"\n总览图已写入 {plot_summary(rows, figure_dir)}\n表格已写入 {table_dir}")
    else:
        print("尚无已完成的训练结果，仅生成了学习率调度预览图")


if __name__ == "__main__":
    main()
