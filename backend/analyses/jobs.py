"""분석 작업의 상태를 바꾸는 규칙을 한곳에 모았습니다.

PENDING ──claim──▶ STARTED ──finish──▶ SUCCESS
   ▲                  │
   └──── recover ─────┴──fail──▶ FAILURE

Worker는 언제든 죽을 수 있고, 메시지 큐는 같은 작업을 두 번 배달할 수 있습니다. 그래서

1. claim   : '대기' 상태인 작업만 가져갑니다. 두 Worker가 동시에 잡아도 DB가 한쪽만 통과시킵니다.
2. attempt : 가져갈 때마다 시도 번호가 1씩 늘고, 결과를 저장할 때 번호가 그대로인지 확인합니다.
             멈춘 줄 알고 다른 Worker에 넘긴 작업을 원래 Worker가 뒤늦게 끝내도 결과를 덮어쓰지 못합니다.
3. heartbeat: 처리 중에는 주기적으로 살아 있다는 시각을 남깁니다. 끊기면 recover가 다시 대기로 돌립니다.
"""

import logging
import threading
from contextlib import contextmanager
from datetime import timedelta

from django.conf import settings
from django.contrib.auth import get_user_model
from django.db import close_old_connections, connection, transaction
from django.db.models import F, Q
from django.db.models.functions import Coalesce
from django.utils import timezone
from kombu.exceptions import OperationalError

from .models import AnalysisJob

logger = logging.getLogger(__name__)
Status = AnalysisJob.Status
ACTIVE = (Status.PENDING, Status.STARTED)

QUEUE_DOWN = "분석 대기열에 연결하지 못했습니다. 잠시 후 다시 시도하세요."


class TooManyActiveJobs(Exception):
    """한 사람이 동시에 맡길 수 있는 작업 수를 넘었을 때."""


class LostJob(Exception):
    """처리하는 동안 다른 Worker가 이 작업을 넘겨받았을 때."""


# ----------------------------------------------------
# 접수
# ----------------------------------------------------
@contextmanager
def user_slot(user):
    """사용자별 동시 작업 수를 제한합니다.

    같은 사용자의 요청이 동시에 와도 한 줄로 세우려고 사용자 행을 잠근 뒤 셉니다.
    """
    with transaction.atomic():
        get_user_model().objects.select_for_update().get(pk=user.pk)
        active = AnalysisJob.objects.filter(user=user, status__in=ACTIVE).count()
        if active >= settings.MAX_ACTIVE_JOBS_PER_USER:
            raise TooManyActiveJobs
        yield


def enqueue(job: AnalysisJob) -> bool:
    """작업을 큐에 넣습니다. 큐에 연결할 수 없으면 작업을 실패로 남기고 False."""
    from .tasks import run_analysis

    try:
        result = run_analysis.delay(job.pk)
    except (OperationalError, OSError) as error:
        logger.error("작업 #%s 큐 등록 실패: %s", job.pk, error)
        AnalysisJob.objects.filter(pk=job.pk, status=Status.PENDING).update(
            status=Status.FAILURE, stage="실패",
            error_message=QUEUE_DOWN, completed_at=timezone.now(),
        )
        return False
    AnalysisJob.objects.filter(pk=job.pk).update(
        celery_task_id=result.id or "", queued_at=timezone.now()
    )
    return True


# ----------------------------------------------------
# 처리
# ----------------------------------------------------
def claim(job_id: int, task_id: str = "") -> AnalysisJob | None:
    """대기 중인 작업을 가져옵니다. 이미 누가 가져갔거나 끝난 작업이면 None."""
    now = timezone.now()
    taken = AnalysisJob.objects.filter(pk=job_id, status=Status.PENDING).update(
        status=Status.STARTED, stage="영상 준비", started_at=now, heartbeat_at=now,
        attempt=F("attempt") + 1, celery_task_id=task_id,
    )
    return AnalysisJob.objects.filter(pk=job_id).first() if taken else None


def owned(job: AnalysisJob):
    """내가 가져온 그 시도가 아직 유효할 때만 걸리는 조건."""
    return AnalysisJob.objects.filter(pk=job.pk, status=Status.STARTED, attempt=job.attempt)


@contextmanager
def heartbeat(job: AnalysisJob):
    """처리하는 동안 별도 스레드가 heartbeat_at을 갱신합니다."""
    stop = threading.Event()

    def beat():
        while not stop.wait(settings.JOB_HEARTBEAT_SECONDS):
            try:
                close_old_connections()
                if not owned(job).update(heartbeat_at=timezone.now()):
                    return
            except Exception:  # DB가 잠깐 끊겨도 분석은 계속
                logger.warning("작업 #%s 생존 신호를 남기지 못함", job.pk, exc_info=True)
        connection.close()

    thread = threading.Thread(target=beat, name=f"heartbeat-{job.pk}", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=5)


def fail(job: AnalysisJob, message: str) -> bool:
    return bool(owned(job).update(
        status=Status.FAILURE, stage="실패", error_message=message, completed_at=timezone.now()
    ))


# ----------------------------------------------------
# 복구 (Celery Beat가 주기적으로 실행)
# ----------------------------------------------------
def recover_stuck() -> dict[str, int]:
    """생존 신호가 끊긴 작업과 큐에서 사라진 작업을 다시 대기열에 넣습니다."""
    now = timezone.now()
    result = {"requeued": 0, "failed": 0}

    dead = AnalysisJob.objects.annotate(alive=Coalesce("heartbeat_at", "started_at")).filter(
        status=Status.STARTED, alive__lt=now - timedelta(seconds=settings.JOB_STALE_SECONDS)
    )
    for job in dead:
        lost_camera = job.input_type == AnalysisJob.InputType.IP_WEBCAM and not job.video
        if lost_camera or job.attempt >= settings.JOB_MAX_ATTEMPTS:
            message = (
                "촬영 중에 처리 서버가 멈췄습니다. 다시 촬영하세요." if lost_camera
                else f"처리 서버가 {job.attempt}번 멈춰 분석을 중단했습니다."
            )
            result["failed"] += fail(job, message)
            continue
        # 상태를 되돌린 사람만 다시 넣음 → 복구 작업이 겹쳐 돌아도 한 번만 등록
        if owned(job).update(status=Status.PENDING, stage="다시 대기", heartbeat_at=None):
            logger.warning("작업 #%s 복구: 생존 신호 끊김 (시도 %s회)", job.pk, job.attempt)
            result["requeued"] += enqueue(job)

    # Redis가 비워져 메시지가 사라진 작업. 큐가 길어서 기다리는 중이어도 claim이 중복 처리를 막으므로 안전
    lost = AnalysisJob.objects.filter(status=Status.PENDING).filter(
        Q(queued_at__lt=now - timedelta(seconds=settings.JOB_REQUEUE_SECONDS))
        | Q(queued_at=None, created_at__lt=now - timedelta(seconds=settings.JOB_REQUEUE_SECONDS))
    )
    for job in lost:
        logger.warning("작업 #%s 복구: 오래 대기 중이라 큐에 다시 등록", job.pk)
        result["requeued"] += enqueue(job)
    return result


def purge_old_videos() -> int:
    """보관 기간이 지난 영상 파일을 지웁니다. 사람이 찍힌 영상이므로 필요 이상 두지 않고, 결과 기록은 남깁니다."""
    if settings.VIDEO_RETENTION_DAYS <= 0:
        return 0
    limit = timezone.now() - timedelta(days=settings.VIDEO_RETENTION_DAYS)
    jobs = AnalysisJob.objects.filter(completed_at__lt=limit).exclude(video="", overlay_video="")
    count = 0
    for job in jobs.iterator():
        for file in (job.video, job.overlay_video):
            if file:
                file.delete(save=False)
        job.save(update_fields=["video", "overlay_video"])
        count += 1
    if count:
        logger.info("보관 기간이 지난 영상 %s건 삭제", count)
    return count
