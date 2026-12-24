from __future__ import annotations

# ====================================================
# 56번. 중첩 교차검증으로 모델 조합을 고르고, 바꿀지 판단
# ====================================================
# 55번에서 Random Forest와 TCN을 섞으면 정확도가 올랐지만(88.2 → 92.2%) 우연이 아니라고 말하기 어려웠습니다.
# 새 영상 없이 판단을 더 믿을 수 있게 하려고 두 가지를 바꿨습니다.
#
#   1. 고르는 사람과 시험하는 사람을 나눔 (중첩 교차검증)
#      시험할 사람을 먼저 빼 두고, 남은 네 사람 안에서만 비교해 조합을 고릅니다.
#      → 시험 점수를 보고 유리한 조합을 고르는 일이 없습니다.
#   2. 서비스가 실제로 만나는 세 조건으로 시험
#      video    : 업로드 영상 (서비스처럼 초당 20장)
#      webcam15 : 15fps 웹캠 재현 (앞뒤 정지 + 흔들림)
#      webcam60 : 60fps 휴대폰 재현 (앞뒤 정지 + 흔들림, 초당 20장)
#
# ★ 바꾸는 기준 (결과를 보기 전에 정함. 네 가지를 모두 만족해야 교체)
#   A. 세 조건 평균 정확도의 차이가 95% 구간에서도 0보다 큼 (같은 영상끼리 비교, 영상 단위 재표본추출)
#   B. 다섯 사람 중 네 명 이상에서 정확도가 내려가지 않음
#   C. 가장 못 맞히는 동작의 정확도가 지금보다 낮아지지 않음
#   D. 신뢰도 보정 뒤 오차(ECE)가 0.03 이하
#
# 구성 모델
#   rf       : 지금 서비스 모델 (설계한 특징 + Random Forest 두 개)
#   tcn      : 55번과 같은 TCN, 시드 3개 평균
#   tcn_view : 학습할 때 비스듬히 본 모습(가로 폭 축소) 증강을 더한 TCN
#   et       : 팀 버전의 특징 2,646개 + ExtraTrees를 같은 데이터로 다시 학습
#
# 사용
#   python scripts/56_nested_model_selection.py train rf        (구성 모델마다. 동시에 실행해도 됨)
#   python scripts/56_nested_model_selection.py report
#   → reports/model_upgrade/

import argparse
import importlib.util
import json
import sys
import time
import zlib
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("fps54", Path(__file__).with_name("54_processing_fps_tradeoff.py"))
fps54 = importlib.util.module_from_spec(spec)
_argv, sys.argv = sys.argv, [sys.argv[0]]
spec.loader.exec_module(fps54)
sys.argv = _argv
aug51 = fps54.aug51
sys.path.append(str(fps54.ROOT / "src"))                 # tcn_input, sequence_model

OUT = fps54.ROOT / "reports" / "model_upgrade"
CACHE = fps54.ROOT / "artifacts" / "folds" / "nested"
SUBJECTS = ["S01", "S02", "S03", "S04", "S05"]
LABELS = [f"A{i:03d}" for i in range(1, 18)]
CONDITIONS = ["video", "webcam15", "webcam60"]
CANDIDATES = ["rf", "tcn", "tcn_view", "et", "rf+tcn", "rf+tcn_view", "rf+et", "rf+et+tcn", "rf+et+tcn_view"]
COMPONENTS = ["rf", "tcn", "tcn_view", "et"]
SEEDS, EPOCHS, BATCH = [0, 1, 2], 40, 64
WORKERS = 4


# ----------------------------------------------------
# 데이터
# ----------------------------------------------------
def load(pool):
    """원본 트랙과, 조건별 시험 트랙 목록. 화면 크기는 팀 버전 특징(골반의 화면 위치)에 필요"""
    items = fps54.load_items(pool)
    size = pd.concat([pd.read_csv(p, encoding="utf-8-sig") for p in
                      sorted(Path(aug51.ARGS.keypoint_root).glob("manifest_*.csv"))]).set_index("clip_id")
    items = [{**i, "size": (float(size.loc[i["name"], "width"]), float(size.loc[i["name"], "height"]))} for i in items]
    made = aug51.make_tests(items, 2)
    tests = [("video", o, fps54.thin(v, 3, 0)) for o, v in made["clean"]]
    tests += [("webcam15", o, v) for o, v in made["wc15"]]
    tests += [("webcam60", o, fps54.thin(v, 3, 0)) for o, v in made["wc60"]]
    return items, tests


def aug_view(item, rng):
    """비스듬히 본 모습: 카메라가 옆으로 돌아간 만큼 몸의 가로 폭이 줄어 보임 (0~50도)"""
    p = item["points"].astype(float)
    center = np.nanmedian(p[:, [11, 12], 0][p[:, [11, 12], 0] > 0])
    q = p.copy()
    q[..., 0] = center + (p[..., 0] - center) * np.cos(np.deg2rad(rng.uniform(0, 50)))
    return {**item, "points": aug51._keep_zero(q, p).astype(np.float32)}


aug51.AUGS["view"] = aug_view
aug51.ORDER.insert(1, "view")
FOREST_AUG = (["fps", "pad", "speed"], 6, 0.7)             # 서비스 모델과 같은 설정
TCN_AUG = (["fps", "pad", "speed", "mirror", "camera", "noise"], 10, 0.7)   # 55번과 같은 설정
AUG = {"rf": FOREST_AUG, "et": FOREST_AUG, "tcn": TCN_AUG,
       "tcn_view": ([*TCN_AUG[0], "view"], 10, 0.7)}


# ----------------------------------------------------
# 구성 모델: fit(트랙) → 시험 트랙의 확률을 돌려주는 함수
# ----------------------------------------------------
def fit_rf(tracks, pool, _):
    models = aug51.fit(tracks, aug51.featurize(tracks, pool, train=True))

    def predict(tests):
        rows = [aug51.proba_from(models, f) for f in pool.map(aug51.track_vectors, tests, chunksize=4)]
        return np.stack([np.full(len(LABELS), 1 / len(LABELS)) if r is None else r for r in rows])
    return predict, models


def tree_windows(item):
    from services import ensemble_model as team

    track = [(float(t), *team.frame_values(p.astype(np.float32), *item["size"]), 0.9)
             for t, p in zip(item["times"], item["points"])]
    return [np.nan_to_num(team.tree_features(s)[0]) for s in team.window_sequences(track)]


def fit_et(tracks, pool, seed):
    from sklearn.ensemble import ExtraTreesClassifier

    windows = pool.map(tree_windows, tracks, chunksize=4)
    x = np.concatenate([np.stack(w) for w in windows if w]).astype(np.float32)
    y = [t["action"] for t, w in zip(tracks, windows) for _ in w]
    model = ExtraTreesClassifier(1000, class_weight="balanced", random_state=seed, n_jobs=8).fit(x, y)

    def predict(tests):
        rows = pool.map(tree_windows, tests, chunksize=4)
        return np.stack([model.predict_proba(np.stack(w)).mean(0) if w else np.full(len(LABELS), 1 / len(LABELS)) for w in rows])
    return predict, model


def make_sequence(item):
    from tcn_input import sequence

    return sequence(item["times"], item["points"])


def tensors(items, pool, device):
    import torch

    x, m = zip(*pool.map(make_sequence, items, chunksize=8))
    return torch.from_numpy(np.stack(x)).to(device), torch.from_numpy(np.stack(m)).to(device)


def train_net(x, m, y, seed):
    """구조와 학습 횟수는 55번에서 시험 점수를 보기 전에 정한 값 그대로"""
    import torch
    from torch import nn

    from sequence_model import TCN

    torch.manual_seed(seed)
    model = TCN(classes=len(LABELS)).to(x.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 2e-3, total_steps=EPOCHS * (len(x) // BATCH + 1))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    for _ in range(EPOCHS):
        for index in torch.randperm(len(x)).to(x.device).split(BATCH):
            if len(index) < 2:
                continue
            optimizer.zero_grad()
            loss_fn(model(x[index], m[index]), y[index]).backward()
            optimizer.step()
            schedule.step()
    return model.eval()


def fit_tcn(tracks, pool, _):
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    x, m = tensors(tracks, pool, device)
    y = torch.tensor([LABELS.index(t["action"]) for t in tracks], device=device)
    nets = [train_net(x, m, y, seed) for seed in SEEDS]

    def predict(tests):
        tx, tm = tensors(tests, pool, device)
        with torch.no_grad():
            return np.mean([n(tx, tm).softmax(1).cpu().numpy() for n in nets], 0)
    return predict, nets


FIT = {"rf": fit_rf, "et": fit_et, "tcn": fit_tcn, "tcn_view": fit_tcn}


def build(component, items, held):
    names, copies, prob = AUG[component]
    return aug51.build_train([i for i in items if i["subject"] not in held], names, copies, prob,
                             seed=zlib.crc32(f"56/{component}/{'-'.join(held)}".encode()))


def train(component):
    """한 사람을 뺀 모델 5개(최종 시험용)와 두 사람을 뺀 모델 10개(고르기용)의 예측을 저장"""
    CACHE.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with Pool(WORKERS) as pool:
        items, tests = load(pool)
        for held in [(s,) for s in SUBJECTS] + list(combinations(SUBJECTS, 2)):
            path = CACHE / f"{component}_{'-'.join(held)}.npz"
            if path.exists():
                continue
            predict, _ = FIT[component](build(component, items, held), pool, 0)
            index = [k for k, (_, o, _) in enumerate(tests) if o["subject"] in held]
            np.savez_compressed(path, index=index, proba=predict([tests[k][2] for k in index]).astype(np.float32))
            print(f"{component} {held} ({time.time() - started:.0f}초)", flush=True)


# ----------------------------------------------------
# 비교와 판단
# ----------------------------------------------------
def report():
    sys.path.insert(0, str(Path(__file__).parent))
    calib = importlib.import_module("52_fit_confidence_calibration")
    from sklearn.linear_model import LogisticRegression

    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(WORKERS) as pool:
        _, tests = load(pool)
    condition = np.array([c for c, _, _ in tests])
    clip = np.array([o["name"] for _, o, _ in tests])
    subject = np.array([o["subject"] for _, o, _ in tests])
    truth = np.array([LABELS.index(o["action"]) for _, o, _ in tests])

    def proba(name, held):
        """held를 빼고 학습한 모델의 예측. 섞을 때는 같은 비중"""
        out = np.full((len(tests), 17), np.nan)
        parts = [np.load(CACHE / f"{c}_{'-'.join(held)}.npz") for c in name.split("+")]
        out[parts[0]["index"]] = np.mean([p["proba"] for p in parts], 0)
        return out

    def balanced(ok, rows):
        """세 조건의 정확도를 같은 비중으로 평균"""
        return np.mean([ok[rows & (condition == c)].mean() for c in CONDITIONS])

    outer = {}                                              # 이름 → 처음 보는 사람에 대한 예측
    for name in CANDIDATES:
        outer[name] = np.zeros((len(tests), 17))
        for s in SUBJECTS:
            rows = subject == s
            outer[name][rows] = proba(name, (s,))[rows]

    # 안쪽 비교: s를 시험할 때는 s가 한 번도 쓰이지 않은 점수로만 고름
    chosen, inner_rows = {}, []
    for s in SUBJECTS:
        scores = {}
        for name in CANDIDATES:
            each = []
            for i in SUBJECTS:
                if i != s:
                    p, rows = proba(name, tuple(sorted((s, i)))), subject == i
                    ok = np.zeros(len(tests), bool)
                    ok[rows] = p[rows].argmax(1) == truth[rows]
                    each.append(balanced(ok, rows))
            scores[name] = float(np.mean(each))
            inner_rows.append({"test_subject": s, "candidate": name, "inner_accuracy": round(scores[name], 4)})
        chosen[s] = max(CANDIDATES, key=lambda n: (round(scores[n], 6), -n.count("+")))
    outer["nested"] = np.zeros((len(tests), 17))
    for s in SUBJECTS:
        rows = subject == s
        outer["nested"][rows] = outer[chosen[s]][rows]

    everyone = np.ones(len(tests), bool)
    clips = np.unique(clip)
    rng = np.random.default_rng(0)
    pick = rng.integers(0, len(clips), (10000, len(clips)))

    def per_clip(ok):
        """영상마다 세 조건 평균 (영상 한 개 = 값 한 개)"""
        table = pd.DataFrame({"clip": clip, "condition": condition, "ok": ok.astype(float)})
        return table.groupby(["clip", "condition"])["ok"].mean().groupby("clip").mean().loc[clips].to_numpy()

    def calibration(p):
        """네 사람으로 보정하고 남은 사람으로 확인"""
        x, ok = calib.features(p), (p.argmax(1) == truth).astype(int)
        conf = np.zeros(len(p))
        for s in SUBJECTS:
            te = subject == s
            conf[te] = LogisticRegression(C=1.0, max_iter=1000).fit(x[~te], ok[~te]).predict_proba(x[te])[:, 1]
        sure = conf >= 0.8
        return calib.ece(conf, ok), sure.mean(), ok[sure].mean()

    base_clip = per_clip(outer["rf"].argmax(1) == truth)
    summary = []
    for name in [*CANDIDATES, "nested"]:
        ok = outer[name].argmax(1) == truth
        diff = per_clip(ok) - base_clip
        low, high = np.percentile(diff[pick].mean(1), [2.5, 97.5])
        by_action = [per_clip(ok)[[c.split("_")[1] == a for c in clips]].mean() for a in LABELS]
        ece, sure, sure_acc = calibration(outer[name])
        summary.append({
            "model": name, "accuracy": balanced(ok, everyone),
            **{c: ok[condition == c].mean() for c in CONDITIONS},
            "diff": diff.mean(), "diff_low": low, "diff_high": high,
            **{s: balanced(ok, subject == s) for s in SUBJECTS},
            "worst_action": LABELS[int(np.argmin(by_action))], "worst_accuracy": min(by_action),
            "ece": ece, "certain_ratio": sure, "certain_accuracy": sure_acc,
        })
    summary = pd.DataFrame(summary).round(4)
    summary.to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(inner_rows).to_csv(OUT / "inner_selection.csv", index=False)
    per = pd.DataFrame({n: [per_clip(outer[n].argmax(1) == truth)[[c.split("_")[1] == a for c in clips]].mean()
                            for a in LABELS] for n in [*CANDIDATES, "nested"]}, index=LABELS).round(4)
    per.to_csv(OUT / "per_action.csv", index_label="action")
    np.savez_compressed(CACHE / "outer.npz", condition=condition, clip=clip, subject=subject, truth=truth,
                        **{n.replace("+", "__"): p.astype(np.float32) for n, p in outer.items()})

    base, new = (summary.set_index("model").loc[n] for n in ("rf", "nested"))
    better = sum(new[s] >= base[s] - 1e-9 for s in SUBJECTS)
    checks = {
        "A_차이의_95%_구간이_0보다_큼": bool(new["diff_low"] > 0),
        "B_네_명_이상에서_내려가지_않음": bool(better >= 4),
        "C_가장_못_맞히는_동작이_나빠지지_않음": bool(new["worst_accuracy"] >= base["worst_accuracy"]),
        "D_보정_뒤_ECE_0.03_이하": bool(new["ece"] <= 0.03),
    }
    decision = {"chosen_per_subject": chosen, "checks": checks, "replace": all(checks.values())}
    (OUT / "decision.json").write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(summary.to_string(index=False))
    print(per.to_string())
    print(json.dumps(decision, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["train", "report"])
    parser.add_argument("component", nargs="?", choices=COMPONENTS)
    args = parser.parse_args()
    train(args.component) if args.command == "train" else report()
