"""관절 트랙 → 딥러닝 모델(TCN)의 입력. torch 없이 시험할 수 있게 따로 둠"""

from __future__ import annotations

import numpy as np

RATE, LENGTH = 15.0, 128        # 초당 15칸, 최대 8.5초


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
