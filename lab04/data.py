"""下载、清洗《时间机器》并按原文顺序划分语料。"""
import re
import string
from pathlib import Path
from urllib.request import urlopen

import torch

DATA_URL = "https://d2l-data.s3-accelerate.amazonaws.com/timemachine.txt"
VOCAB = " " + string.ascii_lowercase
CHAR_TO_ID = {char: i for i, char in enumerate(VOCAB)}


def load_text(data_dir):
    path = Path(data_dir) / "timemachine.txt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(DATA_URL, timeout=30) as response:
            path.write_bytes(response.read())

    text = re.sub("[^a-zA-Z]+", " ", path.read_text(encoding="utf-8")).lower().strip()
    # 先切分原文，再在各段内部构造相邻字符对，避免跨集合取标签。
    train_end, val_end = len(text) * 90 // 100, len(text) * 95 // 100
    return text[:train_end], text[train_end:val_end], text[val_end:]


def encode(text, device):
    return torch.tensor([CHAR_TO_ID[c] for c in text], dtype=torch.long, device=device)


def make_streams(text, batch_size, device):
    """每行是一段连续文本，相邻批次沿同一行向后读取。"""
    steps = (len(text) - 1) // batch_size
    tokens = encode(text[:batch_size * steps + 1], device)
    return tokens[:-1].view(batch_size, steps), tokens[1:].view(batch_size, steps)
