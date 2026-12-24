"""영상 → YOLO Pose + ByteTrack → Track ID별 관절 시계열.

학습 데이터(약 60fps)와 같은 시간 간격으로 다시 보간(resample)해서
학습 때와 같은 형태의 DataFrame(<관절>_x_px, <관절>_y_px)을 만듭니다.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from services import metrics
from services.pose_backend import load_pose_model
from src.motion_capture_features import valid_keypoints
from src.pose_utils import COCO_KEYPOINT_NAMES


GPU_BATCH = 8      # 한 번에 GPU로 보내는 프레임 수


class VideoReadError(Exception):
    """영상 파일을 열 수 없거나 프레임이 없을 때."""


@dataclass
class VideoMeta:
    fps: float
    frame_count: int
    duration_sec: float
    width: int
    height: int

    def as_dict(self) -> dict:
        return {
            "fps": round(self.fps, 2),
            "frame_count": self.frame_count,
            "duration_sec": round(self.duration_sec, 2),
            "width": self.width,
            "height": self.height,
        }


@dataclass
class TrackData:
    track_id: int
    frame_indices: list[int] = field(default_factory=list)      # 원본 영상 프레임 번호 (Overlay용)
    times: list[float] = field(default_factory=list)
    keypoints: list[np.ndarray] = field(default_factory=list)   # (17, 2) px
    confidences: list[float] = field(default_factory=list)      # 관절 신뢰도 평균
    rows: list[tuple] = field(default_factory=list)             # 앙상블 모델용 프레임별 특징값

    @property
    def span(self) -> float:
        return self.times[-1] - self.times[0] if len(self.times) > 1 else 0.0


def read_video_meta(path: Path) -> VideoMeta:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise VideoReadError("영상 파일을 열 수 없습니다. (손상되었거나 지원하지 않는 형식)")
    ok, frame = capture.read()
    fps = capture.get(cv2.CAP_PROP_FPS) or 0.0
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    capture.release()
    if not ok or frame is None:
        raise VideoReadError("영상에서 프레임을 읽지 못했습니다.")
    if not 1.0 <= fps <= 240.0:
        fps = 30.0  # 메타데이터가 없는 영상은 30fps로 가정
    height, width = frame.shape[:2]
    return VideoMeta(fps, count, count / fps if count else 0.0, width, height)


_END = object()


def prefetch_frames(
    path: Path, stride: int = 1, buffer: int = 32
) -> Iterator[tuple[int, np.ndarray | None]]:
    """별도 스레드에서 OpenCV로 디코딩한 (원본 프레임 번호, 프레임)을 순서대로 돌려줍니다.

    - 디코딩(CPU)과 YOLO 추론(GPU)이 동시에 진행됩니다.
    - stride=2면 모든 프레임을 grab(압축 해제)하되 BGR 변환(retrieve)은 2장 중 1장만 합니다.
      건너뛴 프레임은 None으로 넘겨 프레임 수를 세고, 시간은 원본 번호로 계산합니다.
    - 디코더는 학습 때와 같은 OpenCV라서 회전·HDR 색 변환 결과가 동일합니다.
    """
    frames: queue.Queue = queue.Queue(maxsize=buffer)
    stop = threading.Event()

    def reader():
        capture = cv2.VideoCapture(str(path))
        try:
            index = 0
            while not stop.is_set() and capture.grab():
                frame = None
                if index % stride == 0:
                    ok, frame = capture.retrieve()
                    if not ok:
                        break
                frames.put((index, frame))
                index += 1
        finally:
            capture.release()
            frames.put(_END)

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    try:
        while (item := frames.get()) is not _END:
            yield item
    finally:
        stop.set()
        while thread.is_alive():  # 중간에 멈춘 경우 reader가 put에서 막히지 않게 비움
            try:
                frames.get_nowait()
            except queue.Empty:
                thread.join(0.05)


class PosePipeline:
    def __init__(self, pose_model_path: Path, tracker_path: Path, project: dict):
        self.tracker = str(tracker_path)
        self.project = project
        self.device = self._device(project.get("device", "auto"))
        self.model, self.engine = load_pose_model(
            pose_model_path, self.device, int(project.get("image_size", 640))
        )
        # GPU는 한 장씩 보내면 계산보다 주고받는 시간이 길어 묶어서 보냄. CPU는 묶어도 빨라지지 않아 한 장씩
        self.batch = 1 if self.device == "cpu" else GPU_BATCH
        # YOLO Tracker 상태는 모델 객체에 붙으므로 동시에 두 영상을 처리하지 않게 잠급니다.
        self._lock = threading.Lock()

    @staticmethod
    def _device(requested: str):
        if requested != "auto":
            return requested
        try:
            import torch

            return 0 if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def frame_stride(self, fps: float) -> int:
        """max_process_fps(0이면 끔)보다 빠른 영상은 프레임을 일정 간격으로 건너뜁니다."""
        max_fps = float(self.project.get("max_process_fps", 0) or 0)
        if max_fps <= 0 or fps <= max_fps * 1.25:
            return 1
        return max(1, round(fps / max_fps))

    def extract_tracks(self, path: Path, meta: VideoMeta) -> tuple[dict[int, TrackData], int]:
        """Track ID별 관절 시계열과 실제로 읽은 프레임 수를 반환합니다."""
        with metrics.stage("wait"):  # 앞 영상이 끝날 때까지 기다린 시간
            self._lock.acquire()
        try:
            with metrics.stage("pose"):
                return self._track_frames(path, meta)
        finally:
            self._lock.release()

    def _track_frames(self, path: Path, meta: VideoMeta) -> tuple[dict[int, TrackData], int]:
        min_box_h = float(self.project.get("min_box_height_ratio", 0.0)) * meta.height
        tracks: dict[int, TrackData] = {}
        counted = 0
        stride = self.frame_stride(meta.fps)

        def batches():
            nonlocal counted
            batch = []
            for index, frame in prefetch_frames(path, stride):
                counted += 1
                if frame is None:
                    continue  # stride로 건너뛴 프레임
                batch.append((index, frame))
                if len(batch) == self.batch:
                    yield batch
                    batch = []
            if batch:
                yield batch

        first = True
        for batch in batches():
            metrics.FRAMES.inc(len(batch))
            # 첫 묶음만 persist=False → 요청마다 Tracker를 새로 만들어
            # 이전 영상의 Track ID가 섞이지 않고, 이후 프레임은 같은 Tracker를 이어 씁니다.
            # 묶어서 보내도 관절만 한꺼번에 찾고, 추적은 프레임 순서대로 한 장씩 합니다.
            results = self.model.track(
                [frame for _, frame in batch],
                persist=not first,
                tracker=self.tracker,
                conf=float(self.project.get("person_confidence", 0.25)),
                imgsz=int(self.project.get("image_size", 640)),
                device=self.device,
                verbose=False,
            )
            first = False
            for (index, _), result in zip(batch, results, strict=True):
                self._add_people(tracks, result, index, index / meta.fps, min_box_h)
        return tracks, counted

    @staticmethod
    def _add_people(tracks: dict[int, TrackData], result, index: int, t: float, min_box_h: float):
        """한 프레임에서 찾은 사람들의 관절을 사람별 기록에 더합니다."""
        boxes, kps = result.boxes, result.keypoints
        if boxes is None or kps is None or boxes.id is None:
            return
        ids = boxes.id.int().cpu().tolist()
        xyxy = boxes.xyxy.cpu().numpy()
        xy = kps.xy.cpu().numpy()
        conf = kps.conf.cpu().numpy() if kps.conf is not None else None
        for i, track_id in enumerate(ids):
            if xyxy[i, 3] - xyxy[i, 1] < min_box_h:
                continue  # 너무 작은(멀리 있는) 사람은 무시
            points = valid_keypoints(xy[i])
            if points is None:
                continue  # 어깨·엉덩이가 안 보이면 Feature를 만들 수 없음
            track = tracks.setdefault(track_id, TrackData(track_id))
            track.frame_indices.append(index)
            track.times.append(t)
            track.keypoints.append(points)
            track.confidences.append(float(conf[i].mean()) if conf is not None else 0.0)


def resample_track(track: TrackData, fps: float, max_gap: float) -> pd.DataFrame:
    """트랙을 학습 FPS 간격으로 보간합니다.

    실제 검출 사이 간격이 max_gap보다 큰 구간(사람이 가려졌던 구간)은 NaN으로 두어
    학습 때처럼 Feature 계산에서 제외되게 합니다.
    """
    times = np.asarray(track.times, dtype=float)
    points = np.asarray(track.keypoints, dtype=float).reshape(len(times), -1)
    target = np.arange(times[0], times[-1] + 1e-9, 1.0 / fps)

    right = np.searchsorted(times, target).clip(1, len(times) - 1)
    gap = times[right] - times[right - 1]
    invalid = gap > max_gap

    columns = {}
    for j, name in enumerate(COCO_KEYPOINT_NAMES):
        for axis, k in (("x", 2 * j), ("y", 2 * j + 1)):
            values = np.interp(target, times, points[:, k])
            values[invalid] = np.nan
            columns[f"{name}_{axis}_px"] = values
    return pd.DataFrame(columns)
