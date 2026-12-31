"""按连续文本流训练或评估一轮，按实际参与预测的字符数统计指标。"""
import math

import torch
from torch.nn import functional as F


def run_epoch(model, streams, seq_len, optimizer=None, clip=1.0):
    training = optimizer is not None
    model.train(training)
    inputs, targets = streams
    state = None
    loss_sum = torch.zeros((), device=inputs.device)
    correct = torch.zeros((), dtype=torch.long, device=inputs.device)

    with torch.set_grad_enabled(training):
        for start in range(0, inputs.size(1), seq_len):
            x = inputs[:, start:start + seq_len]
            y = targets[:, start:start + seq_len]
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits, state = model(x, state)
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())

            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                optimizer.step()
                # 保留上下文，但梯度只在本段内传播。
                state = tuple(s.detach() for s in state)

            loss_sum += loss.detach() * y.numel()
            correct += (logits.argmax(dim=-1) == y).sum()

    avg_loss = loss_sum.item() / targets.numel()
    return {"loss": avg_loss, "ppl": math.exp(avg_loss), "accuracy": correct.item() / targets.numel()}
