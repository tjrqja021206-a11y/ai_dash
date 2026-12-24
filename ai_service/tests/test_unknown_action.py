"""'그 밖의 동작'까지 배운 모델이 17개에 없는 동작을 거르는지. 정해진 확률을 내는 가짜 모델로 확인"""

import numpy as np
import pytest

from services import metrics
from services.action_inference import ActionInferenceService
from services.model_loader import ModelBundle
from services.overlay import _label
from services.pose_pipeline import TrackData


class Fixed:
    def __init__(self, classes, proba):
        self.classes_, self.proba = np.array(classes), np.array(proba)

    def predict_proba(self, x):
        return np.repeat(self.proba[None], len(x), 0)


def predict(classes, proba, other=None, calibration=None):
    info = {"classes": classes, **({"other_class": other} if other else {})}
    model = Fixed([*classes, *([other] if other else [])], proba)
    bundle = ModelBundle(model, model, info, {}, {c: {"action_label": c, "description": c} for c in classes},
                         calibration=calibration)
    service = ActionInferenceService.__new__(ActionInferenceService)   # YOLO를 읽지 않고 판단 부분만
    service.bundle, service.uncertain, service.min_keypoint_conf, service.trim_enabled = bundle, 0.4, 0.6, False
    service.track_vectors = lambda track: ([np.zeros(3)], np.zeros(3))
    times = list(np.arange(30) / 15)
    points = [np.zeros((17, 2), np.float32)] * 30
    return service.predict_track(TrackData(1, times=times, keypoints=points, confidences=[0.9] * 30))


def test_other_wins_means_unknown_action():
    result = predict(["A", "B"], [0.30, 0.10, 0.60], other="OTHER")
    assert result["uncertain_reason"] == "unknown_action"
    assert result["action_id"] == "A"                                # 가장 비슷한 동작은 계속 알려 줌
    assert [t["action_id"] for t in result["top3"]] == ["A", "B"]    # OTHER는 답으로 나오지 않음
    assert result["confidence"] < 0.4


def test_known_action_is_not_affected_by_small_other():
    result = predict(["A", "B"], [0.72, 0.08, 0.20], other="OTHER")
    assert result["uncertain_reason"] is None
    assert result["confidence"] == pytest.approx(0.9)
    assert result["other_probability"] == pytest.approx(0.2)


def test_model_without_other_answers_as_before():
    result = predict(["A", "B"], [0.7, 0.3])
    assert (result["action_id"], result["confidence"], result["other_probability"]) == ("A", 0.7, None)


def test_unknown_action_is_not_shown_or_counted_as_the_nearest_action():
    result = predict(["A", "B"], [0.30, 0.10, 0.60], other="OTHER")
    assert _label(1, result) == "ID1 unknown action"
    counter = metrics.PREDICTIONS.labels("other", "no")
    before = counter._value.get()
    metrics.record_predictions([result])
    assert counter._value.get() == before + 1
