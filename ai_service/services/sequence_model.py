"""관절 좌표의 흐름을 그대로 보는 딥러닝 모델(TCN).

Random Forest는 사람이 설계한 특징(각도·속도)을 보고, TCN은 좌표가 시간에 따라 변하는 모양을 봅니다.
학습(training/scripts/56_nested_model_selection.py)과 서비스가 이 파일의 같은 전처리를 씁니다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

RATE, LENGTH = 15.0, 128        # 초당 15칸, 최대 8.5초
CHANNELS = 96


def sequence(times, points) -> tuple[np.ndarray, np.ndarray]:
    """관절 트랙 → (좌표+속도 68차원 × 128칸, 실제 데이터가 있는 칸 표시)

    골반 가운데를 원점으로 옮기고 몸통 길이로 나눠, 위치와 키의 차이를 없앱니다.
    """
    t = np.asarray(times, float)
    p = np.asarray(points, float).copy()
    p[np.all(p == 0, axis=2)] = np.nan                     # YOLO가 못 찾은 관절
    grid = np.arange(t[0], t[-1] + 1e-9, 1 / RATE)
    out = np.zeros((len(grid), 34))
    for k in range(34):
        values = p[:, k // 2, k % 2]
        ok = np.isfinite(values)
        if ok.any():
            out[:, k] = np.interp(grid, t[ok], values[ok])
    q = out.reshape(-1, 17, 2)
    hip, shoulder = q[:, [11, 12]].mean(1), q[:, [5, 6]].mean(1)
    torso = np.median(np.linalg.norm(shoulder - hip, axis=1)) + 1e-6
    body = (q - hip[:, None]) / torso                      # 자세
    move = np.diff(q, axis=0, prepend=q[:1]) / torso * RATE / 5  # 넘어짐처럼 몸 전체가 움직이는 속도
    x = np.concatenate([body, move], 2).reshape(len(q), -1)
    if len(x) > LENGTH:                                    # 길면 가운데를 사용
        s = (len(x) - LENGTH) // 2
        x = x[s:s + LENGTH]
    mask = np.zeros(LENGTH, np.float32)
    mask[:len(x)] = 1
    return np.pad(x, ((0, LENGTH - len(x)), (0, 0))).T.astype(np.float32), mask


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


class SequenceModel:
    """초깃값만 바꿔 여러 번 학습한 TCN의 확률 평균"""

    def __init__(self, path: Path):
        # weights_only: 숫자만 읽고 파일 안의 코드는 실행하지 않음
        saved = torch.load(path, map_location="cpu", weights_only=True)
        self.classes = [str(c) for c in saved["classes"]]
        self.nets = []
        for state in saved["state_dicts"]:
            net = TCN(classes=len(self.classes))
            net.load_state_dict(state)
            self.nets.append(net.eval())

    def predict_proba(self, times, points) -> np.ndarray:
        x, mask = (torch.from_numpy(a)[None] for a in sequence(times, points))
        with torch.no_grad():
            return np.mean([net(x, mask).softmax(1).numpy()[0] for net in self.nets], 0)
