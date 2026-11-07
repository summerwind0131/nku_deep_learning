"""批量运行实验二。在 lab02 的上一级目录执行：

    python -m lab02.run_experiments --dry-run          # 只列出计划
    python -m lab02.run_experiments                    # 必做实验，3 个种子
    python -m lab02.run_experiments --bonus            # 追加附加题（只用第一个种子）
    python -m lab02.run_experiments --only relu relu_bn --seeds 42

已完成的实验（存在 summary.json）自动跳过；中断过的实验从 last.pth 续训，
所以脚本被打断后直接重新运行即可。单个实验失败不会影响后面的实验，结束时统一汇总。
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
    MAIN_EXPERIMENTS,
    run_name,
)


def parse_args():
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="批量运行 lab02 实验")
    parser.add_argument("--only", nargs="+", choices=list(EXPERIMENTS),
                        help="只运行指定实验，默认运行全部必做实验")
    parser.add_argument("--bonus", action="store_true",
                        help="同时运行附加题（VGG/NiN/GoogLeNet/ResNet），只用第一个种子")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--precision", choices=["fp32", "bf16", "fp16"],
                        default="fp16")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu", "mps"],
                        default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--data-dir", default=str(base_dir / "data"))
    parser.add_argument("--output-dir", default=str(base_dir / "results"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.precision != "fp32" and args.device in {"cpu", "mps"}:
        parser.error("混合精度需要 CUDA；CPU/MPS 请加 --precision fp32")
    return args


def build_plan(args):
    """返回 [(实验名, 种子)]；附加题只跑第一个种子。"""
    if args.only:
        selected = list(args.only)
    else:
        selected = list(MAIN_EXPERIMENTS)
        if args.bonus:
            selected += BONUS_ONLY
    plan = []
    for experiment in selected:
        seeds = args.seeds[:1] if experiment in BONUS_ONLY else args.seeds
        plan.extend((experiment, seed) for seed in seeds)
    return plan


def run_state(run_dir):
    if (run_dir / "summary.json").exists():
        return "done"
    if (run_dir / "last.pth").exists():
        return "resume"
    return "new"


def build_command(args, experiment, seed, run_dir, state):
    command = [sys.executable, "-m", "lab02.train"]
    if state == "resume":
        command += ["--resume", str(run_dir / "last.pth")]
    else:
        command += [
            "--name", run_name(experiment, seed),
            "--seed", str(seed),
            "--epochs", str(args.epochs),
            "--batch-size", str(args.batch_size),
            "--lr", str(args.lr),
            "--precision", args.precision,
            *EXPERIMENTS[experiment]["args"],
        ]
    command += [
        "--device", args.device,
        "--num-workers", str(args.num_workers),
        "--data-dir", args.data_dir,
        "--output-dir", args.output_dir,
    ]
    return command


def run_one(command, log_path):
    """运行训练进程，输出同时显示在终端并写入日志；返回退出码。"""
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

    print(f"共 {len(plan)} 个实验，轮数 {args.epochs}，批大小 {args.batch_size}，"
          f"精度 {args.precision}，设备 {args.device}")
    states = {}
    for experiment, seed in plan:
        name = run_name(experiment, seed)
        states[name] = run_state(output_dir / name)
        print(f"  {name:20s} {states[name]}")
    todo = [item for item in plan if states[run_name(*item)] != "done"]
    print(f"待运行 {len(todo)} 个，已完成 {len(plan) - len(todo)} 个")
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
            # 上次在第一个 epoch 保存检查点之前就中断了，残留目录会让训练拒绝启动。
            shutil.rmtree(run_dir)
        print(f"\n[{index}/{len(todo)}] {name}"
              f"（{'续训' if state == 'resume' else '新建'}）")
        command = build_command(args, experiment, seed, run_dir, state)
        code = run_one(command, log_dir / f"{name}.log")
        if code != 0:
            failed.append(name)
            print(f"!! {name} 失败，退出码 {code}，日志：{log_dir / (name + '.log')}")

    minutes = (time.perf_counter() - start) / 60
    print(f"\n完成，用时 {minutes:.1f} 分钟，失败 {len(failed)} 个")
    if failed:
        print("失败的实验：" + "、".join(failed) + "；修正后重新运行即可继续")
        sys.exit(1)


if __name__ == "__main__":
    main()
