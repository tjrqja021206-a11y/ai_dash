"""저장소의 관절 좌표로 다시 학습해 README의 정확도가 나오는지 확인"""

import argparse

import pandas as pd
import pytest

SUBJECTS = ["S01", "S02", "S03", "S04", "S05"]


@pytest.fixture(scope="module")
def dataset(motion, config):
    rows, clips = [], []
    args = argparse.Namespace(window_sec=2.0, stride_sec=0.25)
    root = motion.ROOT / "data" / "motion_capture_keypoints"
    for path in sorted(root.glob("S0*/*.csv")):
        subject, action, take = path.stem.split("_")
        vectors = motion.clip_vectors(path, args, config)
        clips.append({"clip_id": path.stem, "action_id": action, "clip": vectors["clip"]})
        for vector in vectors["robust2"]:
            rows.append({
                "clip_id": path.stem, "subject": subject,
                "action_id": action, "take": take, "robust2": vector,
            })
    return pd.DataFrame(rows), pd.DataFrame(clips).set_index("clip_id")


def test_every_person_did_every_action(dataset):
    windows, _ = dataset
    counts = windows.groupby("subject")["clip_id"].nunique()
    assert counts.to_dict() == {s: 17 * 3 for s in SUBJECTS}


def test_accuracy_on_unseen_people(motion, config, dataset):
    """한 사람을 빼고 학습한 뒤 그 사람으로 시험한다. 다섯 명을 번갈아 반복한다."""
    windows, clips = dataset
    results = []
    for subject in SUBJECTS:
        train = windows[windows["subject"] != subject]
        test = windows[windows["subject"] == subject]
        assert not set(train["clip_id"]) & set(test["clip_id"])
        results.append(motion.clip_votes(
            motion.run_fold(train, test, "hybrid", config, clips)
        ))
    accuracy = pd.concat(results)["correct"].mean()
    print(f"영상 단위 정확도: {accuracy:.3f}")
    # README의 값은 90.6%. 라이브러리 버전에 따른 차이를 2%p까지 허용한다.
    assert accuracy == pytest.approx(0.906, abs=0.02)
