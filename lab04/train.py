"""实验四单组训练、断点续训、最佳模型测试与指定提示词生成。"""
import csv
import json
import time
from pathlib import Path

import torch

from .config import parse_args
from .data import VOCAB, load_text, make_streams
from .engine import run_epoch
from .generate import PROMPTS, generate, longest_match
from .model import CharLSTM


def resolve_device(name):
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def atomic_save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def write_json(obj, path):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def save_history(history, path):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)


def summarize(model, run_dir, train_text, test_text, history):
    final = [generate(model, p) for p in PROMPTS]
    best = torch.load(run_dir / "best.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(best["model_state_dict"])

    # 测试集仅在验证集选模结束后使用一次。
    test = make_streams(test_text, 1, model.embedding.weight.device)
    metrics = run_epoch(model, test, best["config"]["seq_len"])
    examples = []
    for prompt, last_text in zip(PROMPTS, final):
        continuation = generate(model, prompt)
        examples.append({
            "prompt": prompt, "continuation": continuation, "final_continuation": last_text,
            "train_prompt_count": train_text.count(prompt),
            "longest_match": longest_match(continuation, train_text),
        })
        print(f"[{prompt}]{continuation}")
    write_json(examples, run_dir / "generations.json")

    summary = {
        "num_params": sum(p.numel() for p in model.parameters()),
        "best_epoch": best["epoch"], "best_val_ppl": best["val_ppl"],
        "best_model_test_loss": metrics["loss"], "best_model_test_ppl": metrics["ppl"],
        "best_model_test_accuracy": metrics["accuracy"],
        "final_epoch": history[-1]["epoch"], "final_val_ppl": history[-1]["val_ppl"],
        "total_train_seconds": history[-1]["cum_train_seconds"],
    }
    write_json(summary, run_dir / "summary.json")
    print(f"最佳轮次 {best['epoch']} | val_ppl={best['val_ppl']:.3f} | "
          f"test_ppl={metrics['ppl']:.3f} | test_acc={metrics['accuracy']:.2%}")


def main(argv=None):
    args = parse_args(argv)
    device = resolve_device(args.device)
    if args.resume:
        path = Path(args.resume).resolve()
        run_dir = path.parent
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        history = checkpoint["history"]
        samples = checkpoint["samples"]
        if args.epochs is not None:
            if args.epochs < len(history):
                raise ValueError(f"--epochs 是总轮数，不能小于已完成的 {len(history)} 轮")
            config["epochs"] = args.epochs
        print(f"从 {path} 续训，已完成 {len(history)}/{config['epochs']} 轮")
    else:
        run_dir = (Path(args.output_dir) / args.name).resolve()
        if run_dir.exists():
            raise FileExistsError(f"{run_dir} 已存在，请换一个 --name 或使用 --resume")
        config = {
            "name": args.name, "dataset": "time_machine", "model": "lstm", "optimizer": "adam",
            "embed_dim": args.embed_dim, "hidden_size": args.hidden_size, "num_layers": args.num_layers,
            "epochs": args.epochs, "batch_size": args.batch_size, "seq_len": args.seq_len,
            "lr": args.lr, "clip": args.clip, "seed": args.seed,
            "data_dir": str(Path(args.data_dir).resolve()),
        }
        history, samples = [], []

    train_text, val_text, test_text = load_text(config["data_dir"])
    train = make_streams(train_text, config["batch_size"], device)
    val = make_streams(val_text, 1, device)
    torch.manual_seed(config["seed"])
    model = CharLSTM(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    if args.resume:
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    else:
        run_dir.mkdir(parents=True)

    write_json({
        **config, "output_dir": str(run_dir), "device": device.type, "vocab": VOCAB,
        "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
        "train_chars": len(train_text), "val_chars": len(val_text), "test_chars": len(test_text),
    }, run_dir / "config.json")
    print(f"[{config['name']}] 设备 {device} | 训练/验证/测试字符数 "
          f"{len(train_text)}/{len(val_text)}/{len(test_text)} | 结果 {run_dir}")

    best_ppl = min((row["val_ppl"] for row in history), default=float("inf"))
    elapsed = history[-1]["cum_train_seconds"] if history else 0.0
    if len(history) < config["epochs"]:
        (run_dir / "summary.json").unlink(missing_ok=True)

    for epoch in range(len(history) + 1, config["epochs"] + 1):
        start = time.perf_counter()
        train_metrics = run_epoch(model, train, config["seq_len"], optimizer, config["clip"])
        seconds = time.perf_counter() - start
        elapsed += seconds
        val_metrics = run_epoch(model, val, config["seq_len"])
        history.append({
            "epoch": epoch, "lr": config["lr"],
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"val_{key}": value for key, value in val_metrics.items()},
            "tokens_per_second": train[1].numel() / seconds,
            "train_seconds": seconds, "cum_train_seconds": elapsed,
            "epoch_seconds": time.perf_counter() - start,
        })
        if epoch in (1, 5, 10, 20, 50, 100, config["epochs"]):
            samples.append({"epoch": epoch, "prompt": PROMPTS[0],
                            "continuation": generate(model, PROMPTS[0])})

        is_best = val_metrics["ppl"] < best_ppl
        state = {"config": config, "epoch": epoch, "val_ppl": val_metrics["ppl"],
                 "model_state_dict": model.state_dict()}
        if is_best:
            best_ppl = val_metrics["ppl"]
            atomic_save(state, run_dir / "best.pth")
        atomic_save({
            **state, "optimizer_state_dict": optimizer.state_dict(),
            "history": history, "samples": samples,
        }, run_dir / "last.pth")
        save_history(history, run_dir / "history.csv")
        write_json(samples, run_dir / "generation_history.json")
        print(f"Epoch {epoch}/{config['epochs']} | loss={train_metrics['loss']:.4f} | "
              f"train_ppl={train_metrics['ppl']:.3f} | val_ppl={val_metrics['ppl']:.3f} | "
              f"val_acc={val_metrics['accuracy']:.2%} | train={seconds:.2f}s" + (" *" if is_best else ""))

    summarize(model, run_dir, train_text, test_text, history)


if __name__ == "__main__":
    main()
