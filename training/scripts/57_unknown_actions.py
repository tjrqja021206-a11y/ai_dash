from __future__ import annotations

# ====================================================
# 57번. 학습하지 않은 동작에 "확실"하다고 답하는 문제
# ====================================================
# 서비스는 어떤 영상에도 17개 동작 중 하나로 답합니다. 허리를 굽히거나 물을 마시는 평범한 동작을 넣으면
# "구토 100%", "키오스크 두드리기 99%"처럼 틀린 답을 확신합니다.
#
# 방법: "그 밖의 동작"(OTHER)을 열여덟 번째 동작으로 함께 가르칩니다.
#   - 5일차 영상의 평범한 동작 5가지(굽히기·물 마시기·다리 들기·걷기·손 흔들기) × 3명 = 15개
#   - 17개 동작 영상의 시작 자세로 만든 '가만히 서 있기'
#   OTHER의 확률이 1등이면 '학습하지 않은 동작'으로 보고 판단 불확실로 표시합니다.
#
# 평가: 한 묶음에서 사람 한 명과 평범한 동작 한 가지를 함께 빼고 학습합니다. (다섯 묶음)
#   - 빼 둔 사람의 17개 동작 → 정확도가 떨어지지 않는지
#   - 빼 둔 평범한 동작     → 처음 보는 종류인데도 불확실로 표시하는지
#   - 앉았다 일어나기(sit_stand)는 17개 중 '위에 앉기'와 거의 같은 동작이라 학습에 쓰지 않고 따로 봅니다.
#     이것까지 OTHER로 나오면 동작이 아니라 5일차 카메라의 특징을 외운 것입니다.
#
# 채택 기준 (결과를 보기 전에 정함. 네 가지를 모두 만족해야 채택)
#   1. 17개 동작 정확도(세 조건 평균)가 OTHER 없이 학습한 것보다 1.0%p 넘게 떨어지지 않음
#   2. 17개 동작인데 OTHER로 답한 비율이 3% 이하
#   3. 처음 보는 종류의 평범한 동작 15개 중 절반 이상을 불확실로 표시하고, OTHER 없이 학습한 것의 두 배 이상
#   4. sit_stand를 OTHER로 답한 비율이 절반 이하
#
# 사용
#   python scripts/57_unknown_actions.py train rf 0      ← 구성 모델 하나, 묶음 하나 (0~4)
#   python scripts/57_unknown_actions.py report rf       → reports/model_upgrade/unknown_rf.csv, unknown_rf.json

import importlib.util
import json
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd


def _script(name, file):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    argv, sys.argv = sys.argv, sys.argv[:1]
    spec.loader.exec_module(module)
    sys.argv = argv
    return module


m56 = _script("m56", "56_nested_model_selection.py")
aug51 = m56.aug51

OTHER = "OTHER"
KINDS = ["bend_return", "drink_return", "leg_raise_lower", "walk_turn_walk", "wave"]
KNOWN = list(m56.LABELS)
CLASSES = [*KNOWN, OTHER]
OTHER_COPIES = 20              # 여러 동작이 섞인 칸이라 다른 동작의 두세 배가 되게 함
CACHE = m56.CACHE.parent / "unknown"
OTHER_ROOT = m56.fps54.ROOT / "data" / "day05" / "keypoints"


def load_other(kind):
    items = []
    for path in sorted(OTHER_ROOT.glob(f"S0*/{kind}/*.csv")):
        item = aug51.load_track(path)
        # 17개 동작을 찍은 사람과 번호가 겹쳐 P로 구분 (같은 사람인지는 기록이 없음)
        items.append({**item, "action": OTHER, "kind": kind, "name": f"{kind}_{item['subject']}",
                      "subject": f"P{item['subject'][1:]}", "size": (640.0, 480.0)})
    return items


def standing(items, rng):
    """동작을 시작하기 전 자세로 2~8초 가만히 서 있는 트랙"""
    out = []
    for item in items:
        if item["action"] in ("A002", "A003", "A005"):
            first = {**item, "times": item["times"][:2], "points": item["points"][:2]}
            still = aug51.aug_pad(first, rng, 1.0, 4.0)
            out.append({**still, "action": OTHER, "kind": "standing", "name": f"standing_{item['name']}"})
    return out


def training_tracks(component, items, other, tag):
    """17개 동작은 56번과 같은 증강, OTHER는 원본이 적어 더 많이 증강"""
    names, copies, prob = m56.AUG[component]
    seed = zlib.crc32(f"57/{component}/{tag}".encode())
    known = aug51.build_train(items, names, copies, prob, seed)
    if not other:
        return known
    still = standing(items, np.random.default_rng(seed))
    return known + aug51.build_train(other, names, OTHER_COPIES, prob, seed + 1) \
        + still


def fit_component(component, items, other, pool, tag):
    """(확률 함수, 저장할 모델). other가 비어 있으면 17개만 학습"""
    m56.LABELS = CLASSES if other else KNOWN
    return m56.FIT[component](training_tracks(component, items, other, tag), pool, 0)


def fold_tests(items, tests, k):
    """k번 묶음의 시험 트랙 목록: (조건, 원본, 시험 트랙)"""
    subject, kind = m56.SUBJECTS[k], KINDS[k]
    group = [(c, o, v) for c, o, v in tests if o["subject"] == subject]
    group += [("unknown", o, o) for o in load_other(kind)]
    group += [("sit_stand", o, o) for o in load_other("sit_stand")]
    still = standing([i for i in items if i["subject"] == subject], np.random.default_rng(3))
    return group + [("standing", o, o) for o in still]


def train(component, k):
    CACHE.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with Pool(m56.WORKERS) as pool:
        items, tests = m56.load(pool)
        group = [v for _, _, v in fold_tests(items, tests, k)]
        train_items = [i for i in items if i["subject"] != m56.SUBJECTS[k]]
        other = [i for kind in KINDS if kind != KINDS[k] for i in load_other(kind)]
        for arm in ("base", "other"):
            path = CACHE / f"{arm}_{component}_{k}.npy"
            if not path.exists():
                predict, _ = fit_component(component, train_items, other if arm == "other" else [], pool, str(k))
                np.save(path, predict(group).astype(np.float32))
                print(f"{arm} {component} {k} ({time.time() - started:.0f}초)", flush=True)


def report(components):
    calib = _script("calib52", "52_fit_confidence_calibration.py")
    from sklearn.linear_model import LogisticRegression

    with Pool(m56.WORKERS) as pool:
        items, tests = m56.load(pool)
    rows, proba = [], {"base": [], "other": []}
    for k in range(5):
        for condition, o, _ in fold_tests(items, tests, k):
            rows.append({"fold": k, "condition": condition, "clip": o["name"], "kind": o.get("kind", ""), "action": o["action"]})
        for arm in proba:
            proba[arm].append(np.mean([np.load(CACHE / f"{arm}_{c}_{k}.npy") for c in components], 0))
    table = pd.DataFrame(rows)
    known = table["condition"].isin(m56.CONDITIONS).to_numpy()
    truth = table["action"].to_numpy()
    for arm in proba:
        p = np.concatenate(proba[arm])
        rejected = p.argmax(1) == len(KNOWN)                # base에는 OTHER 칸이 없어 항상 False
        q = p[:, :len(KNOWN)] / p[:, :len(KNOWN)].sum(1, keepdims=True)
        answer = np.array(KNOWN)[q.argmax(1)]
        x, ok = calib.features(q), (answer == truth).astype(int)
        conf = np.zeros(len(p))
        for k in range(5):                                  # 보정도 빼 둔 사람 없이 학습
            fit = known & (table["fold"] != k).to_numpy()
            here = (table["fold"] == k).to_numpy()
            conf[here] = LogisticRegression(C=1.0, max_iter=1000).fit(x[fit], ok[fit]).predict_proba(x[here])[:, 1]
        table[f"{arm}_answer"] = np.where(rejected, OTHER, answer)
        table[f"{arm}_confidence"] = conf.round(4)
        table[f"{arm}_uncertain"] = rejected | (conf < 0.8)

    m56.OUT.mkdir(parents=True, exist_ok=True)
    name = "unknown_" + "_".join(components)
    table.to_csv(m56.OUT / f"{name}.csv", index=False)

    def by_condition(arm):
        ok = table[f"{arm}_answer"] == table["action"]
        return {c: round(float(ok[table["condition"] == c].mean()), 4) for c in m56.CONDITIONS}

    def accuracy(arm):
        ok = table[f"{arm}_answer"] == table["action"]
        return float(np.mean([ok[table["condition"] == c].mean() for c in m56.CONDITIONS]))

    def certain_accuracy(arm):
        sure = table[known & ~table[f"{arm}_uncertain"].to_numpy()]
        return round(float((sure[f"{arm}_answer"] == sure["action"]).mean()), 4)

    def calibration_error(arm):
        """17개 동작에서, OTHER로 거르지 않은 답의 신뢰도 오차"""
        rows = table[known & (table[f"{arm}_answer"] != OTHER).to_numpy()]
        return round(float(calib.ece(rows[f"{arm}_confidence"].to_numpy(),
                                     (rows[f"{arm}_answer"] == rows["action"]).to_numpy().astype(int))), 4)

    part = {c: table[table["condition"] == c] for c in ("unknown", "sit_stand", "standing")}
    values = {
        "components": components,
        "known_accuracy": {a: round(accuracy(a), 4) for a in proba},
        "known_accuracy_by_condition": {a: by_condition(a) for a in proba},
        "known_certain_accuracy": {a: certain_accuracy(a) for a in proba},
        "known_ece": {a: calibration_error(a) for a in proba},
        "known_uncertain": {a: round(float(table.loc[known, f"{a}_uncertain"].mean()), 4) for a in proba},
        "known_answered_other": round(float((table.loc[known, "other_answer"] == OTHER).mean()), 4),
        **{f"{c}_uncertain": {a: f"{int(t[f'{a}_uncertain'].sum())}/{len(t)}" for a in proba} for c, t in part.items()},
        **{f"{c}_answered_other": f"{int((t['other_answer'] == OTHER).sum())}/{len(t)}" for c, t in part.items()},
    }
    flagged = {a: int(part["unknown"][f"{a}_uncertain"].sum()) for a in proba}
    checks = {
        "1_17개_정확도_1%p_넘게_떨어지지_않음": accuracy("other") >= accuracy("base") - 0.01,
        "2_17개인데_OTHER_3%_이하": values["known_answered_other"] <= 0.03,
        "3_모르는_동작_절반_이상이고_두_배_이상": flagged["other"] >= len(part["unknown"]) / 2
        and flagged["other"] >= 2 * flagged["base"],
        "4_sit_stand_OTHER_절반_이하": (part["sit_stand"]["other_answer"] == OTHER).mean() <= 0.5,
    }
    decision = {**values, "checks": {k: bool(v) for k, v in checks.items()}, "adopt": bool(all(checks.values()))}
    (m56.OUT / f"{name}.json").write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    for c, t in part.items():
        if c != "standing":
            print(t[["kind", "clip", "base_answer", "base_confidence", "base_uncertain",
                     "other_answer", "other_confidence", "other_uncertain"]].to_string(index=False))
    print(json.dumps(decision, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(sys.argv[2], int(sys.argv[3]))
    else:
        report(sys.argv[2].split("+"))
