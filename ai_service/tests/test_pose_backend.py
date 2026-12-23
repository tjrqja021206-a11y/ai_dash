"""빠른 엔진으로 바꿔도 결과가 같은지 시험"""

import cv2
import numpy as np
import pytest

from services.model_loader import MODEL_DIR
from services.pose_backend import load_pose_model, openvino_dir

WEIGHTS = MODEL_DIR / "yolo11n-pose.pt"


def frames(path, count=12):
    capture = cv2.VideoCapture(str(path))
    out = []
    while len(out) < count:
        ok, frame = capture.read()
        if not ok:
            break
        out.append(frame)
    return out


@pytest.mark.skipif(not openvino_dir(WEIGHTS).exists(), reason="scripts/export_openvino.py를 먼저 실행")
def test_openvino_finds_the_same_joints_as_pytorch(videos):
    fast, engine = load_pose_model(WEIGHTS, "cpu")
    assert engine == "openvino"
    from ultralytics import YOLO

    exact = YOLO(str(WEIGHTS))
    for frame in frames(videos["people"]):
        a, b = (m.predict(frame, imgsz=640, device="cpu", verbose=False)[0] for m in (exact, fast))
        assert len(a.boxes) == len(b.boxes) > 0
        order_a, order_b = (np.lexsort(r.boxes.xyxy.numpy().T) for r in (a, b))
        np.testing.assert_allclose(
            a.keypoints.xy.numpy()[order_a], b.keypoints.xy.numpy()[order_b], atol=0.5
        )


@pytest.mark.skipif(not openvino_dir(WEIGHTS).exists(), reason="scripts/export_openvino.py를 먼저 실행")
def test_precision_stays_fixed_while_tracking(videos):
    """추적을 시작할 때 모델이 다시 준비되면서 낮은 정밀도로 돌아가지 않아야 함"""
    import openvino as ov

    model, _ = load_pose_model(WEIGHTS, "cpu")
    compiled = []
    original = ov.Core.compile_model

    def spy(self, *args, **kwargs):
        compiled.append(args)
        return original(self, *args, **kwargs)

    ov.Core.compile_model = spy
    try:
        for i, frame in enumerate(frames(videos["people"], 4)):
            model.track(frame, persist=i > 0, device="cpu", imgsz=640, conf=0.25, verbose=False)
    finally:
        ov.Core.compile_model = original
    assert not compiled


def test_falls_back_to_pytorch_when_not_converted(tmp_path):
    copy = tmp_path / WEIGHTS.name
    copy.write_bytes(WEIGHTS.read_bytes())
    assert load_pose_model(copy, "cpu")[1] == "pytorch"
