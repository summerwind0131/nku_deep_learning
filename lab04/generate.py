"""用训练好的 LSTM 续写课件中的 10 条提示词或自定义提示词。"""
import argparse
from pathlib import Path

import torch

from .config import BASE_DIR
from .data import CHAR_TO_ID, VOCAB, encode
from .model import CharLSTM

PROMPTS = [
    "time traveller",
    "traveller",
    "the time traveller says that",
    "when the time traveller returns to the garden",
    "the time traveller begins learning the language",
    "the time traveller determines that",
    "the time traveller knows he will have to stop",
    "when he wakes up",
    "the time traveller finds himself",
    "the time traveller tells the narrator to wait for him",
]


@torch.inference_mode()
def generate(model, prompt, length=50, temperature=0.0):
    """先读入完整提示词，再逐字符反馈预测结果。返回值只包含续写部分。"""
    model.eval()
    x = encode(prompt, model.embedding.weight.device).unsqueeze(0)
    state = None
    output = []
    for _ in range(length):
        logits, state = model(x, state)
        scores = logits[:, -1, :]
        if temperature == 0:
            x = scores.argmax(dim=-1, keepdim=True)
        else:
            x = torch.multinomial((scores / temperature).softmax(dim=-1), 1)
        output.append(x)
    return "".join(VOCAB[i] for i in torch.cat(output, dim=1)[0].tolist())


def longest_match(continuation, train_text):
    """续写中也出现在训练段的最长连续子串长度，不计提示词。"""
    best = 0
    for start in range(len(continuation)):
        # 只需尝试比当前最长记录多一个字符的子串。
        while start + best < len(continuation) and continuation[start:start + best + 1] in train_text:
            best += 1
    return best


def main():
    parser = argparse.ArgumentParser(description="加载 LSTM 检查点并续写")
    parser.add_argument("--checkpoint", type=Path, default=BASE_DIR / "results/lstm_s42/best.pth")
    parser.add_argument("--prompt", help="默认依次使用课件的 10 条提示词")
    parser.add_argument("--length", type=int, default=50)
    parser.add_argument("--temperature", type=float, default=0.0, help="0 为贪心解码，正数为温度采样")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.length <= 0 or args.temperature < 0:
        parser.error("length 必须为正数，temperature 不能为负")
    prompts = [args.prompt.lower()] if args.prompt is not None else PROMPTS
    if any(not p.strip() or any(c not in CHAR_TO_ID for c in p) for p in prompts):
        parser.error("提示词仅支持英文字母和空格")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = CharLSTM(checkpoint["config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    torch.manual_seed(args.seed)
    for prompt in prompts:
        continuation = generate(model, prompt, args.length, args.temperature)
        print(f"[{prompt}]{continuation}")


if __name__ == "__main__":
    main()
