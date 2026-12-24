"""관절 좌표의 흐름을 그대로 보는 딥러닝 모델(TCN).

Random Forest는 사람이 설계한 특징(각도·속도)을 보고, TCN은 좌표가 시간에 따라 변하는 모양을 봅니다.
서비스에는 넣지 않았습니다. 비교 실험(scripts/56_nested_model_selection.py)에서만 씁니다.
"""

from __future__ import annotations

import torch
from torch import nn

CHANNELS = 96


class Block(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, 5, padding=2 * dilation, dilation=dilation, groups=channels),
            nn.Conv1d(channels, channels, 1), nn.BatchNorm1d(channels), nn.GELU(), nn.Dropout(0.2),
        )

    def forward(self, x):
        return x + self.net(x)


class TCN(nn.Module):
    """앞뒤 프레임을 점점 넓게 보는 1차원 합성곱. 마지막에 전체 구간의 평균과 최댓값으로 판단."""

    def __init__(self, inputs=68, classes=17):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(inputs, CHANNELS, 3, padding=1), nn.BatchNorm1d(CHANNELS), nn.GELU())
        self.blocks = nn.Sequential(*[Block(CHANNELS, d) for d in (1, 2, 4, 8, 1, 2, 4, 8)])
        self.head = nn.Sequential(nn.Dropout(0.4), nn.Linear(CHANNELS * 2, classes))

    def forward(self, x, mask):
        h = self.blocks(self.stem(x))
        m = mask[:, None]
        mean = (h * m).sum(2) / m.sum(2)
        peak = h.masked_fill(m == 0, -1e4).amax(2)
        return self.head(torch.cat([mean, peak], 1))
