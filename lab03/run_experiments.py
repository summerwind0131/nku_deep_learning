"""批量运行实验三。在 lab03 上一级目录执行：

    python -m lab03.run_experiments --dry-run
    python -m lab03.run_experiments --bonus --dry-run
    python -m lab03.run_experiments --bonus --data-dir lab02/data
    python -m lab03.run_experiments --group init --data-dir lab02/data
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .experiments import (
    BONUS_ONLY,
    EXPERIMENTS,
    GROUPS,
    MAIN_EXPERIMENTS,
    resolve_config,
    run_name,
)


def parse_args():
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="批量运行 lab03 实验")
    parser.add_argument("--only", nargs="+", choices=list(EXPERIMENTS))
    parser.add_argument("--group", nargs="+", choices=list(GROUPS))
    parser.add_argument("--bonus", action="store_true", help="包含附加题实验")
    parser.add_argument("--bonus-only", action="store_true", help="只运行附加题实验")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--epochs", type=int, default=None,
                        help="统一覆盖除 bs_1 外的训练轮数（默认沿用各自设置）")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu", "mps"], default="auto")
    parser.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--preload", choices=["auto", "device", "cpu", "none"], default="auto")
    parser.add_argument("--data-dir", default=str(base_dir / "data"))
    parser.add_argument("--output-dir", default=str(base_dir / "results"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.only and args.group:
        parser.error("--only 和 --group 请只选其一")
    if args.precision and args.precision != "fp32" and args.device in {"cpu", "mps"}:
        parser.error("混合精度需要 CUDA；CPU/MPS 请使用 fp32")
    return args


def build_plan(args):
    if args.only:
        selected = list(args.only)
    elif args.group:
        selected = list(dict.fromkeys(exp for g in args.group for exp in GROUPS[g][2]))
    elif args.bonus_only:
        selected = list(BONUS_ONLY)
    else:
        selected = list(MAIN_EXPERIMENTS) + (BONUS_ONLY if args.bonus else [])
    return [(exp, seed) for exp in selected for seed in args.seeds]


def run_state(run_dir):
    if (run_dir / "summary.json").exists():
        return "done"
    if (run_dir / "last.pth").exists():
        return "resume"
    return "new"


def extra_overrides(args, experiment):
    extra = []
    if args.epochs is not None and experiment != "bs_1":
        extra += ["--epochs", str(args.epochs)]
    if args.precision is not None:
        extra += ["--precision", args.precision]
    return extra


def build_command(args, experiment, seed, run_dir, state):
    command = [sys.executable, "-m", "lab03.train"]
    if state == "resume":
        command += ["--resume", str(run_dir / "last.pth")]
        if args.epochs is not None and experiment != "bs_1":
            command += ["--epochs", str(args.epochs)]
    else:
        command += [
            "--name", run_name(experiment, seed),
            "--seed", str(seed),
            *EXPERIMENTS[experiment]["args"],
            *extra_overrides(args, experiment),
        ]
    command += [
        "--device", args.device,
        "--num-workers", str(args.num_workers),
        "--preload", args.preload,
        "--data-dir", args.data_dir,
        "--output-dir", args.output_dir,
    ]
    return command


def run_one(command, log_path):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    with log_path.open("a", encoding="utf-8") as log:
        log.write("$ " + " ".join(command) + "\n")
        process = subprocess.Popen(
            command,
            cwd=Path(__file__).resolve().parent.parent,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        for line in process.stdout:
            print("    " + line, end="")
            log.write(line)
        return process.wait()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    log_dir = output_dir / "_logs"
    plan = build_plan(args)

    print(f"共 {len(plan)} 项实验 | 设备: {args.device} | 预加载: {args.preload} | 数据: {args.data_dir}")
    print(f"{'实验名':26s} {'状态':8s} {'优化器':7s} {'初始化':15s} "
          f"{'bs':>6s} {'lr':>8s} {'调度':14s} {'wd':>8s} {'轮数':>4s}")
    print("-" * 106)

    states = {}
    for experiment, seed in plan:
        name = run_name(experiment, seed)
        state = run_state(output_dir / name)
        states[name] = state
        cfg = resolve_config(experiment, extra_overrides(args, experiment))
        opt = cfg["optimizer"] + (("+mn" if cfg["nesterov"] else "+m") if cfg["momentum"] > 0 else "")
        print(f"{name:26s} {state:8s} {opt:7s} {cfg['init']:15s} "
              f"{cfg['batch_size']:6d} {cfg['lr']:8.4g} {cfg['scheduler']:14s} "
              f"{cfg['weight_decay']:8.4g} {cfg['epochs']:4d}")

    todo = [item for item in plan if states[run_name(*item)] != "done"]
    print(f"\n待运行 {len(todo)} 个，已完成 {len(plan) - len(todo)} 个")
    if args.dry_run or not todo:
        return

    log_dir.mkdir(parents=True, exist_ok=True)
    failed = []
    start = time.perf_counter()
    for index, (experiment, seed) in enumerate(todo, 1):
        name = run_name(experiment, seed)
        run_dir = output_dir / name
        state = states[name]
        if state == "new" and run_dir.exists():
            shutil.rmtree(run_dir)
        print(f"\n[{index}/{len(todo)}] {name}（{'续训' if state == 'resume' else '新建'}）")
        code = run_one(build_command(args, experiment, seed, run_dir, state), log_dir / f"{name}.log")
        if code != 0:
            failed.append(name)
            print(f"!! {name} 失败，退出码 {code}，日志：{log_dir / (name + '.log')}")

    print(f"\n完成，用时 {(time.perf_counter() - start) / 60:.1f} 分钟，失败 {len(failed)} 个")
    if failed:
        print("失败的实验：" + "、".join(failed) + "；修正后重新运行即可继续")
        sys.exit(1)


if __name__ == "__main__":
    main()
