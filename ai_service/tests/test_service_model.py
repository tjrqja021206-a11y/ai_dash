"""서비스에 넣은 모델 파일이 학습할 때와 같은 답을 내는지. 저장소의 관절 좌표를 서비스 코드에 그대로 넣음

이미 학습에 쓴 영상이라 정확도를 재는 시험이 아닙니다. 모델 파일이 바뀌거나 전처리가 어긋난 것을 잡습니다.
(처음 보는 사람에 대한 정확도는 training/reports/model_upgrade/에 있음)
"""

import csv
from pathlib import Path

import numpy as np
import pytest

from services.action_inference import ActionInferenceService
from services.model_loader import load_bundle
from services.pose_pipeline import TrackData
from src.motion_capture_features import valid_keypoints
from src.pose_utils import COCO_KEYPOINT_NAMES

DATA = Path(__file__).resolve().parents[2] / "training" / "data"
pytestmark = pytest.mark.skipif(not DATA.exists(), reason="관절 좌표 데이터가 없는 환경")


@pytest.fixture(scope="module")
def service():
    return ActionInferenceService(load_bundle())


def answer(service, path):
    times, points = [], []
    with path.open(encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            if float(row["pose_detected"]) == 1:
                xy = [[float(row[f"{j}_x_px"] or 0), float(row[f"{j}_y_px"] or 0)] for j in COCO_KEYPOINT_NAMES]
                xy = valid_keypoints(np.nan_to_num(np.array(xy, np.float32)))
                if xy is not None:
                    times.append(float(row["time_sec"]))
                    points.append(xy)
    return service.predict_track(TrackData(1, times=times, keypoints=points, confidences=[0.9] * len(times)))


def test_files_and_code_agree_on_trained_videos(service):
    paths = sorted((DATA / "motion_capture_keypoints" / "S03").glob("S03_A*_T02.csv"))
    assert len(paths) == 17
    wrong = [p.stem for p in paths if answer(service, p)["action_id"] != p.stem.split("_")[1]]
    assert len(wrong) <= 1, wrong


def test_ordinary_movements_are_not_called_dangerous(service):
    """허리 굽히기를 '구토 100%'라고 답하던 문제가 다시 생기지 않게 함"""
    if not service.bundle.rejects_unknown:
        pytest.skip("그 밖의 동작을 배우지 않은 모델")
    paths = [p for kind in ("bend_return", "drink_return", "wave")
             for p in sorted((DATA / "day05" / "keypoints").glob(f"S0*/{kind}/*.csv"))]
    assert len(paths) == 9
    results = [answer(service, p) for p in paths]
    assert sum(r["uncertain_reason"] == "unknown_action" for r in results) >= 8
