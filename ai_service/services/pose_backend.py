"""관절을 찾는 모델(YOLO11n-Pose)을 어떤 엔진으로 실행할지 고릅니다.

- GPU가 있으면 PyTorch(.pt)
- CPU면 OpenVINO로 변환한 모델. 없으면 PyTorch로 실행 (결과는 같고 느릴 뿐)

⚠ OpenVINO는 최신 서버 CPU에서 속도를 위해 자동으로 낮은 정밀도(bf16)를 씁니다. 재 보니 관절 위치가
  평균 1픽셀, 최대 31픽셀 어긋나고 검출된 사람 수가 달라지는 장면도 있었습니다. 그래서 정밀도를 f32로
  고정합니다. 이렇게 하면 PyTorch와 결과가 같으면서 약 1.9배 빠릅니다. (tests/test_pose_backend.py)
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from pathlib import Path

import numpy as np

logger = logging.getLogger("uvicorn.error")


def openvino_dir(pt_path: Path) -> Path:
    """ultralytics가 변환 결과를 저장하는 폴더 이름 규칙"""
    return pt_path.with_name(f"{pt_path.stem}_openvino_model")


@contextmanager
def _full_precision():
    """이 안에서 준비되는 OpenVINO 모델은 f32로 계산합니다. (ultralytics에는 이 설정을 넘길 방법이 없음)"""
    import openvino as ov

    original = ov.Core.compile_model

    def compile_model(self, model, device_name=None, config=None, **kwargs):
        config = {**(config or {}), "INFERENCE_PRECISION_HINT": "f32"}
        return original(self, model, device_name, config, **kwargs)

    ov.Core.compile_model = compile_model
    try:
        yield
    finally:
        ov.Core.compile_model = original


def load_pose_model(pt_path: Path, device, image_size: int = 640):
    """(모델, 엔진 이름). 첫 요청이 느려지지 않도록 여기서 한 번 실행해 둡니다."""
    from ultralytics import YOLO  # import가 무거우므로 사용할 때 로드

    blank = np.zeros((image_size, image_size, 3), np.uint8)
    converted = openvino_dir(pt_path)
    if device == "cpu" and converted.exists():
        try:
            with _full_precision():
                model = YOLO(str(converted), task="pose")
                model.predict(blank, imgsz=image_size, device="cpu", verbose=False)
            return model, "openvino"
        except Exception:  # 지원하지 않는 CPU여도 서비스는 떠야 함
            logger.exception("OpenVINO를 쓸 수 없어 PyTorch로 실행합니다.")
    model = YOLO(str(pt_path))
    model.predict(blank, imgsz=image_size, device=device, verbose=False)
    return model, "pytorch"
