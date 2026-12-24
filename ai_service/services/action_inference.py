"""Track ID별 관절 시계열 → Random Forest(hybrid) 예측.

학습 스크립트(training/scripts/48_test_motion_capture_actions.py)의
clip_vectors()·run_fold()와 같은 순서로 계산합니다.

  1. 트랙 전체에서 Frame Feature 35개(robust 15 + extended 20)를 계산
  2. 2초 창을 0.25초 간격으로 잘라 창마다 5가지 통계(175차원) → 창 모델 확률
  3. 트랙 전체 요약(503차원) → Clip 모델 확률
  4. hybrid 확률 = (창 확률 평균 + Clip 확률) / 2  → 가장 큰 동작이 예측값
     모델이 '그 밖의 동작'까지 배웠고 그 확률이 가장 크면 → 학습하지 않은 동작(판단 불확실)
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np

from services import metrics
from services.model_loader import ModelBundle
from services.pose_pipeline import (
    PosePipeline,
    TrackData,
    read_video_meta,
    resample_track,
)
from services.temporal import trim_static
from src.motion_capture_features import (
    clip_descriptor,
    extended_frame_features,
    robust_frame_features,
    vertical_speed_features,
    window_stats,
)


logger = logging.getLogger("uvicorn.error")


def calibrated_confidence(proba: np.ndarray, calibration: dict | None) -> float:
    """모델 확률(17개) → '이 예측이 맞을 확률'.

    Random Forest의 1위 확률은 17개 동작에 나눠 준 몫이라 실제 정답률보다 훨씬 낮습니다
    (사람 교차 검증: 정답률 0.89인데 평균 1위 확률 0.43). 처음 보는 사람의 예측 2,295건으로 학습한
    로지스틱 회귀(training/scripts/52_fit_confidence_calibration.py)로 바꿉니다.
    입력 Feature 계산은 52번 features()와 같아야 합니다.
    """
    p = np.asarray(proba, dtype=float)
    if calibration is None:
        return float(p.max())
    srt = np.sort(p)[::-1]
    p1, p2 = srt[0], srt[1]
    eps = 1e-6
    values = {
        "p1": p1,
        "p2": p2,
        "margin": p1 - p2,
        "log_ratio": np.log((p1 + eps) / (p2 + eps)),
        "entropy": float(-(p * np.log(p + eps)).sum() / np.log(len(p))),
    }
    z = float(calibration["intercept"]) + sum(
        float(c) * values[name] for name, c in zip(calibration["features"], calibration["coef"])
    )
    return float(1.0 / (1.0 + np.exp(-z)))


class VideoTooShortError(Exception):
    """영상이 너무 짧아 동작을 판단할 수 없을 때."""


class ActionInferenceService:
    def __init__(self, bundle: ModelBundle):
        self.bundle = bundle
        self.pipeline = PosePipeline(bundle.pose_model_path, bundle.tracker_path, bundle.project)
        self.device, self.engine = self.pipeline.device, self.pipeline.engine
        info, project = bundle.info, bundle.project
        self.fps = float(info["fps"])
        self.window = int(round(float(info["window_sec"]) * self.fps))
        self.stride = max(1, int(round(float(info["stride_sec"]) * self.fps)))
        self.min_valid = int(info["min_valid_frames"])
        self.min_track_sec = float(project.get("min_track_seconds", 1.0))
        self.max_gap = float(project.get("max_gap_seconds", 0.25))
        self.uncertain = float(project.get("uncertain_threshold", 0.4))
        # 보정을 쓰면 '정답 가능성'에 맞춘 기준으로 판단 불확실 여부를 정함
        # 입력 품질 안전장치: 보정기는 전신이 잘 보이는 영상(관절 신뢰도 약 0.9)으로 학습했으므로,
        # 관절 신뢰도가 이보다 낮은 입력(몸 일부만 보임·누운 화면)은 보정값과 관계없이 불확실로 둠
        self.min_keypoint_conf = 0.0
        if bundle.calibration is not None:
            self.uncertain = float(project["calibration"].get("uncertain_threshold", 0.8))
            self.min_keypoint_conf = float(project["calibration"].get("min_keypoint_conf", 0.6))
        trim = project.get("static_trim", {}) or {}
        self.trim_enabled = bool(trim.get("enabled", False))
        self.trim_kwargs = {
            "pre": float(trim.get("pre_sec", 0.6)),
            "post": float(trim.get("post_sec", 0.8)),
            "motion_rel": float(trim.get("motion_rel", 0.2)),
            "min_frames": self.min_valid,
        }

    @property
    def version(self) -> str:
        return self.bundle.version

    def summary(self) -> dict:
        return self.bundle.summary()

    def frame_stride(self, fps: float) -> int:
        return self.pipeline.frame_stride(fps)

    def extract_tracks(self, path: Path, meta):
        return self.pipeline.extract_tracks(path, meta)

    # ------------------------------------------------
    # Feature
    # ------------------------------------------------
    def track_vectors(self, track: TrackData):
        """(창 Feature 목록, Clip Feature 또는 None)"""
        df = resample_track(track, self.fps, self.max_gap)
        frame = np.c_[robust_frame_features(df), extended_frame_features(df)]
        valid = np.isfinite(frame).all(axis=1)

        windows = []
        n = len(df)
        starts = range(0, max(1, n - self.window + 1), self.stride)
        for start in starts:
            end = min(n, start + self.window)
            rows = frame[start:end][valid[start:end]]
            if len(rows) >= self.min_valid:
                windows.append(window_stats(rows))

        vertical = vertical_speed_features(df)
        whole = valid & np.isfinite(vertical).all(axis=1)
        clip = (
            clip_descriptor(frame[whole], vertical[whole])
            if whole.sum() >= self.min_valid else None
        )
        return windows, clip

    def track_proba(self, track: TrackData) -> tuple[np.ndarray | None, int]:
        """hybrid 확률 = (창 확률 평균 + Clip 확률) / 2, 그리고 창 수."""
        windows, clip = self.track_vectors(track)
        if not windows or clip is None:
            return None, 0
        window_proba = self.bundle.window_model.predict_proba(np.stack(windows)).mean(0)
        clip_proba = self.bundle.clip_model.predict_proba(clip.reshape(1, -1))[0]
        return (window_proba + clip_proba) / 2.0, len(windows)

    def predict_track(self, track: TrackData) -> dict | None:
        proba, window_count = self.track_proba(track)
        if proba is None:
            return None

        # 웹캠처럼 동작 앞뒤로 오래 서 있던 구간이 있으면, 그 구간을 학습 영상 수준으로 줄인 트랙도
        # 예측해 두 확률의 기하평균을 씁니다. (둘 다 동의하는 동작이 강해지고, 동작 후 자세 정보도 유지)
        trimmed_sec = 0.0
        if self.trim_enabled:
            short, trimmed_sec = trim_static(track, **self.trim_kwargs)
            if trimmed_sec > 0:
                short_proba, _ = self.track_proba(short)
                if short_proba is not None:
                    combined = np.sqrt(proba * short_proba)
                    if combined.sum() > 0:
                        proba = combined / combined.sum()
                else:
                    trimmed_sec = 0.0

        # '그 밖의 동작'까지 배운 모델: 그 칸이 1등이면 17개에 없는 동작으로 보고,
        # 나머지 17개는 합이 1이 되게 되돌려 이전과 같은 방법으로 순위와 신뢰도를 계산
        other_probability = None
        if self.bundle.rejects_unknown:
            other_probability, proba = float(proba[-1]), proba[:-1]
            unknown = other_probability > proba.max()
            proba = proba / max(proba.sum(), 1e-9)
        else:
            unknown = False

        classes = self.bundle.classes
        order = np.argsort(proba)[::-1]
        best = classes[order[0]]
        model_probability = float(proba[order[0]])
        # confidence = 보정이 있으면 '이 예측이 맞을 확률'(처음 보는 사람 교차 검증으로 맞춘 값),
        #              없으면 모델 1위 확률
        confidence = calibrated_confidence(proba, self.bundle.calibration)
        keypoint_conf = float(np.mean(track.confidences))
        if unknown:
            uncertain_reason = "unknown_action"
            # 17개 중에 답이 있다는 가정으로 낸 값이라, 실제로 그럴 확률을 곱해 낮춤
            confidence *= 1 - other_probability
        elif confidence < self.uncertain:
            uncertain_reason = "low_confidence"
        elif keypoint_conf < self.min_keypoint_conf:
            uncertain_reason = "low_input_quality"
        else:
            uncertain_reason = None
        action = self.bundle.actions[best]
        return {
            "track_id": int(track.track_id),
            "action_id": best,
            "action_label": action["action_label"],
            "action_name": action["description"],
            "confidence": round(confidence, 4),
            "model_probability": round(model_probability, 4),
            "calibrated": self.bundle.calibration is not None,
            "is_uncertain": uncertain_reason is not None,
            "uncertain_reason": uncertain_reason,
            "other_probability": None if other_probability is None else round(other_probability, 4),
            "top3": [
                {
                    "action_id": classes[i],
                    "action_label": self.bundle.actions[classes[i]]["action_label"],
                    "probability": round(float(proba[i]), 4),
                }
                for i in order[:3]
            ],
            "window_count": window_count,
            "trimmed_static_sec": round(trimmed_sec, 2),
            "frame_count": len(track.times),
            "duration_sec": round(track.span, 2),
            "mean_keypoint_conf": round(float(np.mean(track.confidences)), 3),
        }

    # ------------------------------------------------
    # 영상 한 건 처리
    # ------------------------------------------------
    def analyze_video(self, path: Path, overlay_dir: Path | None = None) -> dict:
        """overlay_dir를 주면 Skeleton Overlay 영상도 만들어 응답의 overlay에 정보를 넣습니다."""
        started = time.perf_counter()
        meta = read_video_meta(path)
        if 0 < meta.duration_sec < self.min_track_sec:
            raise VideoTooShortError(
                f"영상이 너무 짧습니다. ({meta.duration_sec:.1f}초 < {self.min_track_sec}초)"
            )

        tracks, frames_read = self.extract_tracks(path, meta)
        if frames_read == 0:
            raise VideoTooShortError("영상에서 프레임을 읽지 못했습니다.")

        predictions, skipped = [], []
        for track in sorted(tracks.values(), key=lambda t: t.track_id):
            if track.span < self.min_track_sec or len(track.times) < self.min_valid:
                skipped.append(track.track_id)
                continue
            with metrics.stage("classify"):
                result = self.predict_track(track)
            if result is None:
                skipped.append(track.track_id)
            else:
                predictions.append(result)

        if predictions:
            status, message = "ok", f"{len(predictions)}명의 동작을 예측했습니다."
        elif tracks:
            status = "no_valid_person"
            message = "사람은 검출됐지만 동작을 판단할 만큼 오래·선명하게 보이지 않았습니다."
        else:
            status, message = "no_person", "영상에서 사람을 찾지 못했습니다."

        inference_ms = int((time.perf_counter() - started) * 1000)
        overlay, overlay_error = None, None
        if overlay_dir is not None and tracks:
            from services.overlay import render_overlay

            try:
                with metrics.stage("overlay"):
                    info = render_overlay(
                        path, meta, tracks,
                        {p["track_id"]: p for p in predictions},
                        overlay_dir,
                        analysis_stride=self.frame_stride(meta.fps),
                    )
                overlay = {k: v for k, v in info.items() if k != "path"}
                overlay["url"] = f"/overlay/{info['id']}"
            except Exception as error:  # Overlay 실패가 예측 결과를 막지 않게 함
                logger.exception("Overlay 생성 실패")
                overlay_error = f"Overlay 영상을 만들지 못했습니다: {error}"

        return {
            "status": status,
            "message": message,
            "model_version": self.version,
            "video": {**meta.as_dict(), "frames_read": frames_read},
            "predictions": predictions,
            "skipped_track_ids": skipped,
            "uncertain_threshold": self.uncertain,
            "processing_ms": inference_ms,
            "overlay": overlay,
            "overlay_error": overlay_error,
            "total_ms": int((time.perf_counter() - started) * 1000),
        }
