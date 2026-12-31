"""字符嵌入、单向 LSTM 和逐位置字符预测。"""
from torch import nn

from .data import VOCAB


class CharLSTM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embedding = nn.Embedding(len(VOCAB), config["embed_dim"])
        self.lstm = nn.LSTM(config["embed_dim"], config["hidden_size"],
                            num_layers=config["num_layers"], batch_first=True)
        self.fc = nn.Linear(config["hidden_size"], len(VOCAB))

    def forward(self, x, state=None):
        # x: [批量, 时间步]，logits: [批量, 时间步, 字符数]
        output, state = self.lstm(self.embedding(x), state)
        return self.fc(output), state
