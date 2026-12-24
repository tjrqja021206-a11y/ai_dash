"""Celery 작업: 영상 확보 → FastAPI 추론 → Django ORM 저장.

상태 흐름: PENDING → STARTED → SUCCESS 또는 FAILURE
"""

import logging
from pathlib import Path

from celery import shared_task
from celery.exceptions import SoftTimeLimitExceeded
from django.conf import settings
from django.core.files import File
from django.core.files.base import ContentFile
from django.db import transaction
from django.utils import timezone

from .camera_capture import CameraError, capture_clip
from .jobs import LostJob, claim, fail, heartbeat, owned, purge_old_videos, recover_stuck
from .models import AnalysisJob, PersonPrediction
from .services import AIServiceError, download_overlay, predict_video

logger = logging.getLogger(__name__)


def _set_stage(job: AnalysisJob, stage: str) -> None:
    job.stage = stage
    if not owned(job).update(stage=stage):
        raise LostJob


def _obtain_video(job: AnalysisJob) -> Path:
    """업로드 영상이면 그 경로, IP Webcam이면 지정 시간만큼 수집해 저장한 경로."""
    if job.input_type == AnalysisJob.InputType.UPLOAD:
        if not job.video:
            raise CameraError("업로드된 영상이 없습니다.")
        return Path(job.video.path)
    if job.video:  # 촬영은 끝났는데 분석 중에 멈춘 작업 → 다시 찍지 않고 저장된 영상을 분석
        return Path(job.video.path)

    url = settings.ALLOWED_CAMERAS.get(job.camera_name)
    if not url:
        raise CameraError(f"허용되지 않은 카메라입니다: {job.camera_name}")
    _set_stage(job, "카메라 연결 중")

    def started():
        # 첫 프레임을 받은 순간 → 화면이 이 시각부터 녹화 초를 셉니다
        job.capture_started_at = timezone.now()
        job.save(update_fields=["capture_started_at"])
        _set_stage(job, f"영상 수집 중 ({job.capture_seconds}초)")

    temp = Path(settings.MEDIA_ROOT) / "captures" / f"job_{job.pk}_tmp.mp4"
    capture_clip(
        url,
        job.capture_seconds,
        temp,
        settings.CAMERA_OPEN_TIMEOUT_SECONDS,
        rotate=settings.CAMERA_ROTATION.get(job.camera_name, 0),
        max_side=settings.CAMERA_MAX_SIDE,
        on_start=started,
    )
    # 수집한 영상도 업로드와 같은 방식(FileField)으로 보관 → 결과 화면에서 재생 가능
    with temp.open("rb") as file:
        job.video.save(f"camera_job_{job.pk}.mp4", File(file), save=False)
        job.save(update_fields=["video"])
    temp.unlink(missing_ok=True)
    return Path(job.video.path)


def _save_overlay(job: AnalysisJob, result: dict) -> None:
    """AI 서버가 만든 Overlay 영상을 받아 media/overlays/에 저장. 실패해도 분석 결과는 유지."""
    overlay = result.get("overlay") or {}
    if not overlay.get("url"):
        if result.get("overlay_error"):
            logger.warning("작업 #%s Overlay 없음: %s", job.pk, result["overlay_error"])
        return
    try:
        content = download_overlay(overlay["url"])
    except AIServiceError as error:
        logger.warning("작업 #%s %s", job.pk, error)
        return
    if job.overlay_video:
        job.overlay_video.delete(save=False)  # 재실행 시 이전 파일 정리
    job.overlay_video.save(f"overlay_job_{job.pk}.mp4", ContentFile(content), save=False)


@shared_task(
    bind=True,
    # soft 제한을 넘으면 SoftTimeLimitExceeded로 FAILURE를 기록하고, 그래도 안 끝나면 30초 뒤 강제 종료
    soft_time_limit=settings.ANALYSIS_TIME_LIMIT_SECONDS,
    time_limit=settings.ANALYSIS_TIME_LIMIT_SECONDS + 30,
)
def run_analysis(self, job_id: int) -> str:
    job = claim(job_id, self.request.id or "")
    if job is None:
        logger.info("작업 #%s 건너뜀: 이미 처리했거나 삭제된 작업", job_id)
        return "skipped"
    logger.info("작업 #%s 시작 (%s, 시도 %s회)", job.pk, job.input_type, job.attempt)

    try:
        with heartbeat(job):
            video_path = _obtain_video(job)
            _set_stage(job, "AI 분석 중")
            result = predict_video(video_path)
            _set_stage(job, "결과 저장")
            _save_overlay(job, result)
            _save_result(job, result)
        logger.info("작업 #%s 완료: %s", job.pk, job.result_message)
        return job.status

    except LostJob:
        logger.warning("작업 #%s 결과 버림: 다른 Worker가 다시 처리 중", job_id)
        _discard_overlay(job)
        return "lost"
    except (CameraError, AIServiceError, OSError) as error:
        message = str(error)
    except SoftTimeLimitExceeded:
        message = (
            f"분석 시간이 제한({settings.ANALYSIS_TIME_LIMIT_SECONDS}초)을 넘어 중단했습니다. "
            "더 짧은 영상으로 다시 시도하세요."
        )
    except Exception as error:  # 예상 못 한 오류도 FAILURE로 남김
        logger.exception("작업 #%s 예기치 않은 오류", job_id)
        message = f"예기치 않은 오류: {error}"

    fail(job, message)
    logger.warning("작업 #%s 실패: %s", job_id, message)
    return AnalysisJob.Status.FAILURE


def _discard_overlay(job: AnalysisJob) -> None:
    """넘겨준 작업에서 만든 관절 영상이 주인 없는 파일로 남지 않게 지웁니다."""
    current = AnalysisJob.objects.filter(pk=job.pk).values_list("overlay_video", flat=True).first()
    if job.overlay_video and job.overlay_video.name != current:
        job.overlay_video.delete(save=False)


def _save_result(job: AnalysisJob, result: dict) -> None:
    """결과를 한 번에 저장합니다. 그사이 다른 Worker가 넘겨받았으면 LostJob."""
    video = result.get("video", {})
    with transaction.atomic():
        saved = owned(job).update(
            status=AnalysisJob.Status.SUCCESS,
            stage="완료",
            result_status=result.get("status", ""),
            result_message=result.get("message", "")[:200],
            video_duration_sec=video.get("duration_sec"),
            video_fps=video.get("fps"),
            processing_ms=result.get("processing_ms"),
            model_version=result.get("model_version", "")[:60],
            overlay_video=job.overlay_video.name or "",
            error_message="",
            completed_at=timezone.now(),
        )
        if not saved:
            raise LostJob
        job.predictions.all().delete()  # 재실행 시 중복 방지
        PersonPrediction.objects.bulk_create(
            [
                PersonPrediction(
                    job=job,
                    track_id=p["track_id"],
                    action_id=p["action_id"],
                    action_label=p["action_label"],
                    confidence=p["confidence"],
                    # AI 서버가 보정된 정답 가능성으로 판단한 값을 우선 사용
                    is_uncertain=p.get("is_uncertain", p["confidence"] < settings.UNCERTAIN_THRESHOLD),
                    uncertain_reason=p.get("uncertain_reason") or "",
                    top3=p.get("top3", []),
                    window_count=p.get("window_count", 0),
                    frame_count=p.get("frame_count", 0),
                    duration_sec=p.get("duration_sec", 0),
                    mean_keypoint_conf=p.get("mean_keypoint_conf"),
                )
                for p in result.get("predictions", [])
            ]
        )
    job.refresh_from_db()


@shared_task
def recover_stuck_jobs() -> dict[str, int]:
    return recover_stuck()


@shared_task
def purge_expired_videos() -> int:
    return purge_old_videos()
