from __future__ import annotations

# ====================================================
# 54번. 초당 몇 장을 봐야 정확도가 유지되는지
# ====================================================
# 추론 시간의 약 90%는 사람 관절을 찾는 단계(YOLO Pose)이고, 이 시간은 처리하는 프레임 수에 비례합니다.
# 그래서 영상을 초당 60장이 아니라 30, 15, 10장만 봤을 때 정확도가 얼마나 떨어지는지 잽니다.
#
# 방법: 사람 교차 검증. 한 사람을 빼고 서비스와 같은 설정으로 학습한 뒤, 뺀 사람의 영상에서
#       프레임을 일정 간격으로 솎아 내고 서비스와 같은 코드로 Feature를 계산해 맞히는지 봅니다.
#       시작 위치에 따른 우연을 줄이려고 간격마다 최대 4개의 시작 위치를 모두 시험합니다.
#
# 사용
#   python scripts/54_processing_fps_tradeoff.py
#   → reports/processing_fps/summary.csv

import importlib.util
import json
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "processing_fps"
EXPERIMENT = "fps+pad+speed:6:0.7"      # 서비스에 올린 모델의 학습 설정
STRIDES = [1, 2, 3, 4, 5, 6, 8, 12]     # 60fps 영상에서 몇 장마다 하나를 볼지
WORKERS = joblib.cpu_count()

_argv, sys.argv = sys.argv, [sys.argv[0]]
spec = importlib.util.spec_from_file_location("aug51", Path(__file__).with_name("51_train_augmented_motion_model.py"))
aug51 = importlib.util.module_from_spec(spec)
sys.modules["aug51"] = aug51
spec.loader.exec_module(aug51)
sys.argv = _argv
from services.action_inference import calibrated_confidence  # noqa: E402  (51번이 경로를 추가함)

CALIBRATION = json.loads((ROOT.parent / "ai_service/models/calibration.json").read_text(encoding="utf-8"))


def thin(item, stride, offset):
    return {**item, "times": item["times"][offset::stride], "points": item["points"][offset::stride]}


def fold_models(items, subject, pool, cache=None):
    """subject를 뺀 네 사람으로 학습한 모델 (오래 걸리므로 저장해 두고 다시 씀)"""
    path = Path(cache or ROOT / "artifacts" / "folds") / f"{subject}.joblib"
    if path.exists():
        return joblib.load(path)
    names, copies, prob = aug51.parse_exp(EXPERIMENT, {})
    tracks = aug51.build_train([i for i in items if i["subject"] != subject], names, copies, prob,
                               seed=zlib.crc32(f"{EXPERIMENT}/{subject}".encode()))
    models = aug51.fit(tracks, aug51.featurize(tracks, pool, train=True))
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(models, path, compress=3)
    return models


def load_items(pool):
    paths = sorted(Path(aug51.ARGS.keypoint_root).glob("S*/*.csv"))
    return [i for i in pool.map(aug51.load_track, paths, chunksize=4) if i is not None]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    started, rows = time.time(), []
    with Pool(WORKERS) as pool:
        items = load_items(pool)
        for subject in sorted({i["subject"] for i in items}):
            models = fold_models(items, subject, pool)
            classes = list(models[0].classes_)
            tests = [i for i in items if i["subject"] == subject]
            for stride in STRIDES:
                for offset in range(min(stride, 4)):
                    feats = pool.map(aug51.track_vectors, [thin(i, stride, offset) for i in tests], chunksize=4)
                    for item, feat in zip(tests, feats):
                        p = aug51.proba_from(models, feat)
                        rows.append({
                            "stride": stride, "offset": offset, "clip": item["name"], "subject": subject,
                            "action": item["action"],
                            "predicted": None if p is None else classes[int(np.argmax(p))],
                            "confidence": 0.0 if p is None else calibrated_confidence(p, CALIBRATION),
                        })
            print(f"{subject} 완료 ({time.time() - started:.0f}초)", flush=True)

    table = pd.DataFrame(rows)
    table["correct"] = table["predicted"] == table["action"]
    table["certain"] = table["confidence"] >= 0.8
    summary = table.groupby("stride").agg(
        accuracy=("correct", "mean"), certain_ratio=("certain", "mean"), tests=("correct", "size")
    )
    summary["certain_accuracy"] = table[table["certain"]].groupby("stride")["correct"].mean()
    summary.insert(0, "fps", (aug51.FPS / summary.index).round(1))
    # 정확도 차이가 우연인지: 같은 영상끼리 비교해 95% 구간을 구함 (영상 단위 재표본추출)
    clip = table.groupby(["stride", "clip"])["correct"].mean().unstack(0)
    rng = np.random.default_rng(0)
    pick = rng.integers(0, len(clip), (5000, len(clip)))
    for stride in STRIDES:
        diff = (clip[stride] - clip[1]).to_numpy()
        low, high = np.percentile(diff[pick].mean(1), [2.5, 97.5])
        summary.loc[stride, ["diff", "diff_low", "diff_high"]] = diff.mean(), low, high
    summary.round(4).to_csv(OUT / "summary.csv")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
