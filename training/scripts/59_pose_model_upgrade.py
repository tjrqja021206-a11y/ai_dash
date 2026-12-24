from __future__ import annotations

# ====================================================
# 59번. 관절을 찾는 모델을 바꾸면 동작을 더 잘 맞히는지
# ====================================================
# 동작 모델은 그대로 두고, 그 앞에서 관절을 찾는 YOLO11n-Pose만 새 모델로 바꿔 비교합니다.
# 원본 영상에서 관절을 다시 뽑고, 57번과 같은 방법(그 밖의 동작 포함)으로 다시 학습해
# 처음 보는 사람으로 시험합니다. 증강의 난수와 묶음도 57번과 같아 영상마다 짝지어 비교합니다.
#
# 채택 기준 (결과를 보기 전에 정함. 모두 만족해야 채택, 둘 다 만족하면 더 빠른 쪽)
#   A. 세 조건 평균 정확도 차이의 구간 하한 > 0 (후보가 둘이라 95%가 아닌 97.5% 구간)
#   B. 다섯 명 중 네 명 이상에서 내려가지 않음
#   C. 가장 못 맞히는 동작의 정확도가 지금보다 낮아지지 않음
#   D. 보정 뒤 신뢰도 오차(ECE) 0.03 이하
#   E. 처음 보는 종류의 평범한 동작을 불확실로 표시한 수가 줄지 않고, sit_stand를 OTHER로 답한 비율 절반 이하
#   F. CPU 분석 시간이 지금의 1.5배 이하
#
# 사용 (원본 영상은 저장소에 없음)
#   python scripts/59_pose_model_upgrade.py extract yolo26n-pose.pt S01 --videos 영상폴더 --day05 영상폴더
#   python scripts/59_pose_model_upgrade.py train yolo26n-pose 0      ← 0~4
#   python scripts/59_pose_model_upgrade.py report                    → reports/pose_upgrade/

import argparse
import contextlib
import importlib.util
import io
import json
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "artifacts" / "folds" / "pose"
OUT = ROOT / "reports" / "pose_upgrade"
CURRENT, CANDIDATES = "yolo11n-pose", ["yolo26n-pose", "yolo26s-pose"]
DAY05 = {"A001": "bend_return", "A002": "leg_raise_lower", "A003": "walk_turn_walk",
         "A004": "drink_return", "A005": "sit_stand", "A006": "wave"}


def _script(name, file):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def extract(weights, subject, videos, day05):
    """46번과 같은 함수·같은 설정으로 관절 CSV를 만듦. 달라지는 것은 모델뿐"""
    from ultralytics import YOLO

    sys.path.insert(0, str(ROOT))
    e46 = _script("e46", "46_extract_motion_capture_keypoints.py")
    config, model = e46.load_config(), YOLO(weights)
    device = e46.resolve_device(config["device"])
    out = WORK / Path(weights).stem
    links = WORK / "videos"                             # process_clip은 ROOT 아래의 경로만 받음
    for name, source in (("main", videos), ("day05", day05)):
        links.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(FileExistsError):
            (links / name).symlink_to(Path(source).resolve())

    rows = []
    for clip in sorted((links / "main" / subject).glob("*.mp4")):
        with contextlib.redirect_stdout(io.StringIO()):
            item = e46.extract26.process_clip(model, clip, e46.load_action_map(), config, device, out / "main")
        nested = ROOT / item["keypoint_csv"]
        nested.replace(out / "main" / subject / nested.name)
        rows.append(item)
    for folder in (out / "main" / subject).iterdir():
        if folder.is_dir():
            shutil.rmtree(folder)                       # 비워진 동작별 폴더
    pd.DataFrame(rows).to_csv(out / "main" / f"manifest_{subject}.csv", index=False, encoding="utf-8-sig")
    for clip in sorted((links / "day05" / subject).glob("*.mp4")):
        with contextlib.redirect_stdout(io.StringIO()):
            e46.extract26.process_clip(model, clip, DAY05, config, device, out / "day05")
    print(weights, subject, len(rows), "개", flush=True)


def use(name):
    """57번이 읽는 관절 좌표를 이 모델의 것으로 바꿈"""
    m57 = _script("m57", "57_unknown_actions.py")
    if name != CURRENT:
        m57.aug51.ARGS.keypoint_root = str(WORK / name / "main")
        m57.OTHER_ROOT = WORK / name / "day05"
        m57.CACHE = WORK / name / "folds"
    return m57


def train(name, k):
    m57 = use(name)
    m57.CACHE.mkdir(parents=True, exist_ok=True)
    with Pool(m57.m56.WORKERS) as pool:
        items, tests = m57.m56.load(pool)
        group = [v for _, _, v in m57.fold_tests(items, tests, k)]
        known = [i for i in items if i["subject"] != m57.m56.SUBJECTS[k]]
        other = [i for kind in m57.KINDS if kind != m57.KINDS[k] for i in m57.load_other(kind)]
        predict, _ = m57.fit_component("rf", known, other, pool, str(k))
        np.save(m57.CACHE / f"other_rf_{k}.npy", predict(group).astype(np.float32))
    print(name, k, flush=True)


def evaluate(name):
    """시험 영상마다 한 줄: 답, 보정한 신뢰도, 불확실 여부"""
    from sklearn.linear_model import LogisticRegression

    m57 = use(name)
    calib = _script("calib52", "52_fit_confidence_calibration.py")
    with Pool(m57.m56.WORKERS) as pool:
        items, tests = m57.m56.load(pool)
    rows, proba = [], []
    for k in range(5):
        rows += [{"fold": k, "subject": m57.m56.SUBJECTS[k], "condition": c, "clip": o["name"],
                  "kind": o.get("kind", ""), "action": o["action"]} for c, o, _ in m57.fold_tests(items, tests, k)]
        proba.append(np.load(m57.CACHE / f"other_rf_{k}.npy"))
    table, p = pd.DataFrame(rows), np.concatenate(proba)
    assert len(table) == len(p)
    q = p[:, :17] / p[:, :17].sum(1, keepdims=True)
    best = np.array(m57.KNOWN)[q.argmax(1)]
    known = table["condition"].isin(m57.m56.CONDITIONS).to_numpy()
    x, ok = calib.features(q), (best == table["action"].to_numpy()).astype(int)
    conf = np.zeros(len(p))
    for k in range(5):
        here = (table["fold"] == k).to_numpy()
        fit = known & ~here
        conf[here] = LogisticRegression(C=1.0, max_iter=1000).fit(x[fit], ok[fit]).predict_proba(x[here])[:, 1]
    rejected = p.argmax(1) == 17
    table["answer"] = np.where(rejected, m57.OTHER, best)
    table["confidence"], table["uncertain"] = conf.round(4), rejected | (conf < 0.8)
    table["ok"] = (table["answer"] == table["action"]).astype(float)
    kept = known & ~rejected
    return table, float(calib.ece(conf[kept], table["ok"].to_numpy()[kept].astype(int)))


def report():
    OUT.mkdir(parents=True, exist_ok=True)
    conditions = ["video", "webcam15", "webcam60"]
    summary, actions, clips = [], {}, {}
    for name in [CURRENT, *CANDIDATES]:
        table, ece = evaluate(name)
        table.to_csv(OUT / f"{name}.csv", index=False)
        known = table[table["condition"].isin(conditions)]
        mean = lambda by: known.groupby([*by, "condition"])["ok"].mean().groupby(by).mean()   # 세 조건 같은 비중
        clips[name], actions[name] = mean(["clip"]), mean(["action"])
        unknown, sit = (table[table["condition"] == c] for c in ("unknown", "sit_stand"))
        row = {"model": name, "accuracy": known.groupby("condition")["ok"].mean().mean(),
               **known.groupby("condition")["ok"].mean().to_dict(), **mean(["subject"]).to_dict(),
               "worst_action": actions[name].idxmin(), "worst_accuracy": actions[name].min(), "ece": ece,
               "known_uncertain": known["uncertain"].mean(), "certain_accuracy": known[~known["uncertain"]]["ok"].mean(),
               "unknown_uncertain": int(unknown["uncertain"].sum()), "sit_stand_other": int((sit["answer"] == "OTHER").sum())}
        summary.append(row)
    summary = pd.DataFrame(summary).set_index("model")
    base, decision = summary.loc[CURRENT], {}
    rng = np.random.default_rng(0)
    for name in CANDIDATES:
        common = clips[CURRENT].index.intersection(clips[name].index)
        diff = (clips[name][common] - clips[CURRENT][common]).to_numpy()
        low, high = np.percentile(diff[rng.integers(0, len(diff), (10000, len(diff)))].mean(1), [1.25, 98.75])
        summary.loc[name, ["diff", "diff_low", "diff_high", "clips"]] = [diff.mean(), low, high, len(diff)]
        new = summary.loc[name]
        decision[name] = {k: bool(v) for k, v in {
            "A_차이의_구간이_0보다_큼": low > 0,
            "B_네_명_이상에서_내려가지_않음": sum(new[s] >= base[s] - 1e-9 for s in ("S01", "S02", "S03", "S04", "S05")) >= 4,
            "C_가장_못_맞히는_동작이_나빠지지_않음": new["worst_accuracy"] >= base["worst_accuracy"] - 1e-9,
            "D_ECE_0.03_이하": new["ece"] <= 0.03,
            "E_모르는_동작": new["unknown_uncertain"] >= base["unknown_uncertain"] and new["sit_stand_other"] <= 7,
        }.items()}
    summary.round(4).to_csv(OUT / "summary.csv")
    pd.DataFrame(actions).round(4).to_csv(OUT / "per_action.csv")
    (OUT / "decision.json").write_text(json.dumps(decision, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.set_option("display.width", 200)
    print(summary.round(4).T.to_string())
    print(pd.DataFrame(actions).round(3).to_string())
    print(json.dumps(decision, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["extract", "train", "report"])
    parser.add_argument("model", nargs="?")
    parser.add_argument("part", nargs="?", help="extract는 사람(S01), train은 묶음 번호(0~4)")
    parser.add_argument("--videos")
    parser.add_argument("--day05")
    args = parser.parse_args()
    sys.argv = sys.argv[:1]                               # 불러오는 스크립트들이 이 명령을 읽지 않게 함
    if args.command == "extract":
        extract(args.model, args.part, args.videos, args.day05)
    elif args.command == "train":
        train(args.model, int(args.part))
    else:
        report()
