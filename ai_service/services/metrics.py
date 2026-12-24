"""Prometheus로 내보내는 AI 서버 지표. GET /metrics 에서 볼 수 있습니다.

속도뿐 아니라 '모델이 요즘도 잘 맞히고 있는지'를 짐작할 값도 남깁니다.
실제 서비스에는 정답이 없어 정확도를 잴 수 없으므로, 대신 입력 품질(관절 신뢰도)과
판단 불확실 비율이 평소와 달라지는지를 봅니다.
"""

from contextlib import contextmanager
from time import perf_counter

from prometheus_client import Counter, Gauge, Histogram

RATIO = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

STAGE = Histogram(
    "ai_stage_seconds", "추론 단계별 걸린 시간", ["stage"],
    buckets=[0.01, 0.03, 0.1, 0.3, 1, 2, 3, 5, 10, 20, 30, 60, 120],
)
VIDEOS = Counter("ai_videos_total", "처리한 영상 수", ["status"])
FRAMES = Counter("ai_pose_frames_total", "관절을 찾은 프레임 수")
IN_PROGRESS = Gauge("ai_videos_in_progress", "지금 분석하거나 차례를 기다리는 영상 수")
PREDICTIONS = Counter("ai_predictions_total", "사람별 예측 수", ["action_id", "certain"])
CONFIDENCE = Histogram("ai_prediction_confidence", "정답 가능성", buckets=RATIO)
KEYPOINT = Histogram("ai_keypoint_confidence", "관절 신뢰도 평균 (입력 품질)", buckets=RATIO)

# 처음 값이 생기기 전에도 0으로 보이게 해, 그래프와 경고가 빈칸이 되지 않게 함
for _status in ("ok", "no_person", "no_valid_person", "bad_video", "too_short", "error"):
    VIDEOS.labels(_status)


@contextmanager
def stage(name: str):
    started = perf_counter()
    try:
        yield
    finally:
        STAGE.labels(name).observe(perf_counter() - started)


def record_predictions(predictions: list[dict]) -> None:
    for p in predictions:
        # 학습하지 않은 동작은 '가장 비슷한 동작'으로 세지 않음
        action = "other" if p.get("uncertain_reason") == "unknown_action" else p["action_id"]
        PREDICTIONS.labels(action, "no" if p["is_uncertain"] else "yes").inc()
        CONFIDENCE.observe(p["confidence"])
        KEYPOINT.observe(p["mean_keypoint_conf"])
