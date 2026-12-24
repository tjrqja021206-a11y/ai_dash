"""팀 앙상블 모델을 웹 서비스에 연결합니다. (ACTION_ENGINE=ensemble 일 때 사용)

동작을 판단하는 계산은 ensemble_model.py에 있고, 여기서는 ActionInferenceService와 같은 형식의
응답·지표·Overlay를 만듭니다. 그래서 Django와 화면은 어떤 모델인지 몰라도 됩니다.
"""

from __future__ import annotations

import threading

import numpy as np

from services import ensemble_model, metrics
from services.action_inference import ActionInferenceService
from services.model_loader import ModelBundle
from services.pose_pipeline import PosePipeline, TrackData, VideoMeta


class EnsembleInferenceService(ActionInferenceService):
    """영상 한 건의 처리 순서(analyze_video)는 물려받고, 관절 추출과 판단만 바꿉니다."""

    engine = "pytorch"
    version = "team-ensemble"

    def __init__(self, bundle: ModelBundle):
        self.bundle = bundle
        self.models = ensemble_model.load_models()
        self.device = PosePipeline._device("auto")
        self.uncertain = ensemble_model.UNCERTAIN
        self.min_track_sec = 1.0
        self.min_valid = 10  # 이보다 짧으면 ensemble_model도 판단하지 않음
        # YOLO 추적 상태는 모델 객체에 붙으므로 한 번에 한 영상만 처리
        self._lock = threading.Lock()

    def summary(self) -> dict:
        return {
            "model_type": "ExtraTrees + 1D-CNN ensemble",
            "version": self.version,
            "classes": [{"action_id": c, **self.bundle.actions[c]} for c in self.models["ids"]],
            "window_sec": ensemble_model.WINDOW,
            "stride_sec": ensemble_model.STRIDE,
            "pose_model": "yolo11m-pose.pt",
            "calibrated": False,
        }

    def frame_stride(self, fps: float) -> int:
        return max(1, round(fps / ensemble_model.PROCESS_FPS))

    def extract_tracks(self, path, meta: VideoMeta):
        tracks: dict[int, TrackData] = {}

        def keep(track_id, index, keypoints):
            track = tracks.setdefault(track_id, TrackData(track_id))
            track.frame_indices.append(index)
            track.keypoints.append(keypoints)
            metrics.FRAMES.inc()

        with metrics.stage("wait"):
            self._lock.acquire()
        try:
            with metrics.stage("pose"):
                people = ensemble_model.track_people(path, self.models, keep)
        finally:
            self._lock.release()
        for track_id, rows in people.items():
            track = tracks[track_id]
            track.rows = rows
            track.times = [row[0] for row in rows]
            track.confidences = [row[3] for row in rows]
        return tracks, meta.frame_count

    def predict_track(self, track: TrackData) -> dict | None:
        windows = ensemble_model.window_probs(track.rows, self.models)
        if not windows:
            return None
        proba = np.mean(windows, 0)
        ids = self.models["ids"]
        order = np.argsort(proba)[::-1][:3]
        top3 = [
            {
                "action_id": ids[i],
                "action_label": self.bundle.actions[ids[i]]["action_label"],
                "probability": round(float(proba[i]), 4),
            }
            for i in order
        ]
        best = top3[0]
        uncertain = best["probability"] < self.uncertain
        return {
            "track_id": int(track.track_id),
            "action_id": best["action_id"],
            "action_label": best["action_label"],
            "action_name": self.bundle.actions[best["action_id"]]["description"],
            "confidence": best["probability"],
            "model_probability": best["probability"],
            "calibrated": False,
            "is_uncertain": uncertain,
            "uncertain_reason": "low_confidence" if uncertain else None,
            "other_probability": None,
            "top3": top3,
            "window_count": len(windows),
            "trimmed_static_sec": 0.0,
            "frame_count": len(track.times),
            "duration_sec": round(track.span, 2),
            "mean_keypoint_conf": round(float(np.mean(track.confidences)), 3),
        }
