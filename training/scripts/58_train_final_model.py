from __future__ import annotations

# ====================================================
# 58번. 다섯 명 전체로 서비스 모델 학습 (Random Forest + 그 밖의 동작)
# ====================================================
# 56번에서 TCN을 섞지 않기로, 57번에서 '그 밖의 동작'을 함께 가르치기로 정한 결과대로 학습합니다.
# 신뢰도 보정은 처음 보는 사람에 대한 57번의 교차검증 예측으로 학습합니다. (전체로 학습한 모델에게는
# 모두 이미 본 영상이라 실제보다 잘 맞아 보정에 쓸 수 없음)
#
# 사용
#   python scripts/57_unknown_actions.py train rf 0   ← 0~4 모두 먼저 실행
#   python scripts/58_train_final_model.py 2026.12
#   → artifacts/final/ (확인한 뒤 ai_service/models/로 복사)

import importlib.util
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import joblib
import numpy as np

spec = importlib.util.spec_from_file_location("m57", Path(__file__).with_name("57_unknown_actions.py"))
m57 = importlib.util.module_from_spec(spec)
sys.modules["m57"] = m57
spec.loader.exec_module(m57)
m56, aug51 = m57.m56, m57.aug51
FINAL = m56.fps54.ROOT / "artifacts" / "final"


def write_json(name, body):
    (FINAL / name).write_text(json.dumps(body, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def fit_calibration(items, tests):
    calib = m57._script("calib52", "52_fit_confidence_calibration.py")
    from sklearn.linear_model import LogisticRegression

    proba, truth = [], []
    for k in range(5):
        group = m57.fold_tests(items, tests, k)
        rows = [i for i, (condition, _, _) in enumerate(group) if condition in m56.CONDITIONS]
        p = np.load(m57.CACHE / f"other_rf_{k}.npy")[rows][:, :len(m57.KNOWN)]
        proba.append(p / p.sum(1, keepdims=True))          # 서비스와 같이 17개의 합이 1이 되게 되돌림
        truth += [m57.KNOWN.index(group[i][1]["action"]) for i in rows]
    proba = np.concatenate(proba)
    ok = (proba.argmax(1) == np.array(truth)).astype(int)
    model = LogisticRegression(C=1.0, max_iter=1000).fit(calib.features(proba), ok)
    return {
        "method": "logistic_regression", "features": calib.FEATURES,
        "coef": [round(float(c), 6) for c in model.coef_[0]], "intercept": round(float(model.intercept_[0]), 6),
        "n_samples": len(ok), "base_accuracy": round(float(ok.mean()), 4),
        "source": "57번 사람 교차검증 예측 (그 밖의 동작 포함), 58번 학습",
    }


def main(version):
    FINAL.mkdir(parents=True, exist_ok=True)
    with Pool(m56.WORKERS) as pool:
        items, tests = m56.load(pool)
        other = [i for kind in m57.KINDS for i in m57.load_other(kind)]
        _, (window_model, clip_model) = m57.fit_component("rf", items, other, pool, "final")
    joblib.dump(window_model, FINAL / "action_model.joblib", compress=("lzma", 6))
    joblib.dump(clip_model, FINAL / "clip_model.joblib", compress=("lzma", 6))
    calibration = fit_calibration(items, tests)
    write_json("calibration.json", calibration)

    info = json.loads((Path(aug51.ARGS.service_dir) / "models" / "model_info.json").read_text(encoding="utf-8"))
    for old in ("person_clip_acc", "train_windows", "train_tracks"):      # 이전 모델의 값
        info.pop(old, None)
    info.update({
        "version": f"hybrid+other-{version}", "condition": "hybrid + 그 밖의 동작",
        "classes": m57.KNOWN, "other_class": m57.OTHER, "other_training": [*m57.KINDS, "standing"],
        "trained_with": "training/scripts/58_train_final_model.py",
    })
    write_json("model_info.json", info)
    print(info["version"], calibration)


if __name__ == "__main__":
    main(sys.argv[1])
