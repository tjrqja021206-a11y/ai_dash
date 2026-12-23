"""실제 모델로 돌리는 시험 준비

사람이 찍힌 영상을 저장소에 올리지 않으려고, ultralytics에 들어 있는 예시 사진(버스 앞의 사람들)을
조금씩 움직여 짧은 영상으로 만들어 씁니다.
"""

import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OVERLAY_DIR", tempfile.mkdtemp())


def write_video(path: Path, frames, fps: float) -> Path:
    frames = list(frames)
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    for frame in frames:
        writer.write(frame)
    writer.release()
    return path


def people_frames(count: int, width=720, height=960):
    import ultralytics

    image = cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "bus.jpg"))
    room_y, room_x = image.shape[0] - height, image.shape[1] - width
    for i in range(count):
        angle = 2 * np.pi * i / max(1, count)
        x = int(room_x / 2 * (1 + 0.8 * np.sin(angle)))
        y = int(room_y / 2 * (1 + 0.8 * np.cos(angle)))
        yield image[y:y + height, x:x + width]


@pytest.fixture(scope="session")
def videos(tmp_path_factory):
    """이름 → 영상 경로"""
    folder = tmp_path_factory.mktemp("videos")
    empty = [np.full((480, 640, 3), 90, np.uint8)] * 45
    broken = folder / "broken.mp4"
    broken.write_bytes(b"this is not a video")
    return {
        "people": write_video(folder / "people.mp4", people_frames(45), 15),
        "people_30fps": write_video(folder / "people_30fps.mp4", people_frames(60), 30),
        "empty_room": write_video(folder / "empty_room.mp4", empty, 15),
        "short": write_video(folder / "short.mp4", empty[:5], 15),
        "broken": broken,
    }


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient

    from main import app

    with TestClient(app) as test_client:  # 시작할 때 실제 모델을 불러옴
        yield test_client
