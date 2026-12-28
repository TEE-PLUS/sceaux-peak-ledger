"""Pool local load shapes, then attend over the observed history."""
import torch
from torch import nn

from src.dataset import HORIZON


class ResidualConv(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(width, width, 5, dilation=dilation, padding=2 * dilation),
            nn.GroupNorm(4, width), nn.GELU(), nn.Conv1d(width, width, 1))

    def forward(self, x):
        return x + self.block(x)


class PeakNet(nn.Module):
    def __init__(self, feature_count, width=24):
        super().__init__()
        self.local = nn.Sequential(nn.Conv1d(feature_count, width, 1),
                                   ResidualConv(width, 1), ResidualConv(width, 3),
                                   nn.AvgPool1d(8, stride=8))
        self.sequence = nn.GRU(width, width, batch_first=True, bidirectional=True)
        self.attention = nn.Sequential(nn.Linear(2 * width, width), nn.Tanh(),
                                       nn.Linear(width, 1))
        self.head = nn.Sequential(nn.Linear(4 * width + 2 * HORIZON, 64), nn.GELU(),
                                  nn.Dropout(.1), nn.Linear(64, HORIZON))

    def forward(self, x, history):
        local = self.local(x.transpose(1, 2)).transpose(1, 2)
        sequence, _ = self.sequence(local)
        weights = self.attention(sequence).softmax(dim=1)
        summary = (weights * sequence).sum(dim=1)
        yesterday = history[:, -HORIZON:]
        last_week = history[:, -168:-168 + HORIZON]
        code = torch.cat([summary, sequence[:, -1], yesterday, last_week], dim=1)
        return torch.nn.functional.softplus(self.head(code))
