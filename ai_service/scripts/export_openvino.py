"""YOLO Pose 가중치를 OpenVINO 형식으로 변환합니다. Docker 이미지를 만들 때 한 번 실행합니다.

    python scripts/export_openvino.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ultralytics import YOLO  # noqa: E402

from services.pose_backend import openvino_dir  # noqa: E402

weights = ROOT / "models" / "yolo11n-pose.pt"
YOLO(str(weights)).export(format="openvino", imgsz=640, dynamic=True)
print("변환 완료:", openvino_dir(weights))
