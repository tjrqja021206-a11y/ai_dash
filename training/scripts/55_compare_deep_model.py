from __future__ import annotations

# ====================================================
# 55번. 딥러닝 시계열 모델(TCN)과 Random Forest 비교
# ====================================================
# 질문: 사람이 설계한 특징 + Random Forest 대신, 관절 좌표를 그대로 넣는 딥러닝을 쓰면 더 잘 맞히는가?
#
# 공정하게 비교하려고 다음을 똑같이 맞췄습니다.
#   - 데이터 나누기: 한 사람을 빼고 학습, 뺀 사람으로 시험 (다섯 명 번갈아)
#   - 학습 데이터  : 같은 원본 + 같은 종류의 증강
#   - 시험 조건    : clean(원본), wc15(웹캠 재현: 앞뒤 정지 + 15fps + 흔들림)
# 딥러닝은 초깃값에 따라 결과가 달라지므로 시드 3개로 반복합니다.
# 시험 점수를 보고 구조나 학습 횟수를 고르지 않습니다. (아래 설정은 실험 전에 정한 값)
#
# 사용
#   python scripts/55_compare_deep_model.py
#   → reports/deep_model/summary.csv, predictions.csv

import importlib.util
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

spec = importlib.util.spec_from_file_location("fps54", Path(__file__).with_name("54_processing_fps_tradeoff.py"))
fps54 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fps54)
aug51 = fps54.aug51

OUT = fps54.ROOT / "reports" / "deep_model"
RATE, LENGTH = 15.0, 128        # 초당 15장, 최대 8.5초
CHANNELS, EPOCHS, BATCH = 96, 40, 64
SEEDS = [0, 1, 2]


def sequence(item) -> tuple[np.ndarray, np.ndarray]:
    """관절 트랙 → (좌표+속도 68차원 × 128칸, 실제 데이터가 있는 칸 표시)

    골반 가운데를 원점으로 옮기고 몸통 길이로 나눠, 위치와 키의 차이를 없앱니다.
    """
    t = np.asarray(item["times"], float)
    p = np.asarray(item["points"], float).copy()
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


def tensors(items, pool):
    x, m = zip(*pool.map(sequence, items, chunksize=8))
    return torch.from_numpy(np.stack(x)), torch.from_numpy(np.stack(m))


def train(x, m, y, seed):
    torch.manual_seed(seed)
    model = TCN()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.05)
    steps = EPOCHS * (len(x) // BATCH + 1)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 2e-3, total_steps=steps)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    for _ in range(EPOCHS):
        for index in torch.randperm(len(x)).split(BATCH):
            if len(index) < 2:
                continue
            optimizer.zero_grad()
            loss_fn(model(x[index], m[index]), y[index]).backward()
            optimizer.step()
            schedule.step()
    return model.eval()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    started, rows = time.time(), []
    names, _, prob = aug51.parse_exp(fps54.EXPERIMENT, {})
    names = [*names, "mirror", "camera", "noise"]          # 좌표를 그대로 쓰므로 방향·기울기 증강을 더함
    with Pool(fps54.WORKERS) as pool:
        items = fps54.load_items(pool)
        labels = sorted({i["action"] for i in items})
        tests = {k: v for k, v in aug51.make_tests(items, 2).items() if k in ("clean", "wc15")}
        for subject in sorted({i["subject"] for i in items}):
            forest = fps54.fold_models(items, subject, pool)
            tracks = aug51.build_train([i for i in items if i["subject"] != subject], names, 10, prob,
                                       seed=zlib.crc32(f"tcn/{subject}".encode()))
            x, m = tensors(tracks, pool)
            y = torch.tensor([labels.index(t["action"]) for t in tracks])
            nets = [train(x, m, y, seed) for seed in SEEDS]
            for condition, pairs in tests.items():
                pairs = [(o, v) for o, v in pairs if o["subject"] == subject]
                feats = pool.map(aug51.track_vectors, [v for _, v in pairs], chunksize=4)
                rf = np.stack([aug51.proba_from(forest, f) for f in feats])
                tx, tm = tensors([v for _, v in pairs], pool)
                with torch.no_grad():
                    net = np.stack([n(tx, tm).softmax(1).numpy() for n in nets])
                answers = {"random_forest": rf, "tcn_3seeds": net.mean(0), "rf_plus_tcn": (rf + net.mean(0)) / 2,
                           **{f"tcn_seed{s}": net[s] for s in SEEDS}}
                for model, p in answers.items():
                    rows += [{"condition": condition, "model": model, "clip": o["name"], "subject": subject,
                              "action": o["action"], "predicted": labels[k]}
                             for (o, _), k in zip(pairs, p.argmax(1))]
            print(f"{subject} 완료 ({time.time() - started:.0f}초)", flush=True)

    table = pd.DataFrame(rows)
    table["correct"] = table["predicted"] == table["action"]
    table.to_csv(OUT / "predictions.csv", index=False)
    clip = table.groupby(["condition", "model", "clip"])["correct"].mean()
    rng, result = np.random.default_rng(0), []
    for (condition, model), values in clip.groupby(level=[0, 1]):
        base = clip[condition, "random_forest"]
        diff = (values.droplevel([0, 1]) - base).to_numpy()
        low, high = np.percentile(diff[rng.integers(0, len(diff), (5000, len(diff)))].mean(1), [2.5, 97.5])
        result.append({"condition": condition, "model": model, "accuracy": values.mean(),
                       "diff_vs_rf": diff.mean(), "diff_low": low, "diff_high": high})
    summary = pd.DataFrame(result).round(4)
    summary.to_csv(OUT / "summary.csv", index=False)
    print(summary.to_string(index=False))
    print("TCN 파라미터 수:", sum(p.numel() for p in TCN().parameters()))


if __name__ == "__main__":
    main()
