"""작업이 사라지거나 두 번 처리되지 않는지 시험

TransactionTestCase를 쓰는 이유: 여러 Worker를 흉내 내는 스레드는 각자 다른 DB 연결을 쓰므로,
시험 데이터를 실제로 커밋해야 서로 볼 수 있습니다.
"""

import shutil
import tempfile
import threading
import time
from datetime import timedelta
from unittest import mock, skipUnless

from django.contrib.auth.models import User
from django.core.files.base import ContentFile
from django.core.files.uploadedfile import SimpleUploadedFile
from django.db import connection
from django.test import TransactionTestCase, override_settings
from django.utils import timezone
from kombu.exceptions import OperationalError

from . import jobs
from .models import AnalysisJob
from .tasks import run_analysis

MEDIA = tempfile.mkdtemp()
Status = AnalysisJob.Status
RESULT = {
    "status": "ok", "message": "1명의 동작을 예측했습니다.", "processing_ms": 10,
    "video": {"fps": 30.0, "duration_sec": 3.0},
    "predictions": [{"track_id": 1, "action_id": "A003", "action_label": "front_kick",
                     "confidence": 0.9, "is_uncertain": False}],
}


def in_threads(function, count):
    """같은 함수를 동시에 실행하고 결과를 모읍니다."""
    results, gate = [], threading.Barrier(count)

    def run():
        try:
            gate.wait()
            results.append(function())
        finally:
            connection.close()

    threads = [threading.Thread(target=run) for _ in range(count)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    return results


@override_settings(MEDIA_ROOT=MEDIA, JOB_STALE_SECONDS=60, JOB_MAX_ATTEMPTS=2,
                   JOB_REQUEUE_SECONDS=600, MAX_ACTIVE_JOBS_PER_USER=3)
class JobCase(TransactionTestCase):
    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()
        shutil.rmtree(MEDIA, ignore_errors=True)

    def setUp(self):
        self.user = User.objects.create_user("user", password="pw-user-123")
        self.client.force_login(self.user)
        self.delay = mock.patch(
            "analyses.tasks.run_analysis.delay", return_value=mock.Mock(id="task")
        ).start()
        self.addCleanup(mock.patch.stopall)

    def make(self, **fields):
        job = AnalysisJob.objects.create(
            user=self.user, **{"input_type": "UPLOAD", "queued_at": timezone.now(), **fields}
        )
        if job.input_type == "UPLOAD":
            job.video.save("v.mp4", ContentFile(b"video"))
        return job

    def dead(self, **fields):
        """생존 신호가 5분 전에 끊긴 작업"""
        return self.make(status=Status.STARTED, stage="AI 분석 중",
                         heartbeat_at=timezone.now() - timedelta(minutes=5),
                         **{"attempt": 1, **fields})

    def upload(self):
        return self.client.post("/api/v1/analyses/", {
            "input_type": "UPLOAD", "video": SimpleUploadedFile("v.mp4", b"x"),
        })


class SubmitTests(JobCase):
    def test_queue_down_tells_the_user_and_closes_the_job(self):
        self.delay.side_effect = OperationalError("redis down")
        response = self.upload()
        self.assertEqual(response.status_code, 503)
        job = AnalysisJob.objects.get()
        self.assertEqual(job.status, Status.FAILURE)  # '대기'로 영원히 남지 않음
        self.assertIn("대기열", job.error_message)

    def test_one_user_cannot_fill_the_queue(self):
        codes = [self.upload().status_code for _ in range(5)]
        self.assertEqual(codes, [202, 202, 202, 429, 429])
        AnalysisJob.objects.update(status=Status.SUCCESS)
        self.assertEqual(self.upload().status_code, 202)  # 끝나면 다시 접수

    @skipUnless(connection.vendor == "postgresql", "행 잠금은 PostgreSQL에서만 확인 가능")
    def test_limit_holds_when_requests_arrive_together(self):
        def submit():
            try:
                with jobs.user_slot(self.user):
                    AnalysisJob.objects.create(user=self.user, input_type="UPLOAD")
                return True
            except jobs.TooManyActiveJobs:
                return False

        self.assertEqual(sum(in_threads(submit, 12)), 3)


class ProcessTests(JobCase):
    def test_same_message_twice_runs_once(self):
        job = self.make()
        with mock.patch("analyses.tasks.predict_video", return_value=RESULT) as predict:
            self.assertEqual([run_analysis(job.pk), run_analysis(job.pk)], ["SUCCESS", "skipped"])
        self.assertEqual(predict.call_count, 1)

    @skipUnless(connection.vendor == "postgresql", "동시 갱신은 PostgreSQL에서만 확인 가능")
    def test_only_one_of_many_workers_gets_the_job(self):
        job = self.make()
        taken = in_threads(lambda: jobs.claim(job.pk), 12)
        self.assertEqual(sum(t is not None for t in taken), 1)

    def test_late_worker_cannot_overwrite_the_new_result(self):
        """멈춘 줄 알고 넘긴 작업을 원래 Worker가 뒤늦게 끝낸 경우"""
        job = self.make()

        def slow_predict(_):
            # 분석하는 동안 생존 신호가 끊긴 것으로 판단되어 다른 Worker가 넘겨받고 먼저 끝냄
            AnalysisJob.objects.filter(pk=job.pk).update(
                heartbeat_at=timezone.now() - timedelta(minutes=5))
            jobs.recover_stuck()
            with mock.patch("analyses.tasks.predict_video", return_value=RESULT):
                run_analysis(job.pk)
            return {**RESULT, "message": "늦게 끝난 결과", "predictions": []}

        with mock.patch("analyses.tasks.predict_video", side_effect=slow_predict):
            self.assertEqual(run_analysis(job.pk), "lost")
        job.refresh_from_db()
        self.assertEqual((job.status, job.attempt), (Status.SUCCESS, 2))
        self.assertEqual(job.result_message, RESULT["message"])
        self.assertEqual(job.predictions.count(), 1)

    @override_settings(JOB_HEARTBEAT_SECONDS=0.05)
    @skipUnless(connection.vendor == "postgresql", "SQLite는 다른 스레드의 동시 쓰기를 막음")
    def test_heartbeat_keeps_a_long_job_alive(self):
        job = jobs.claim(self.make().pk)
        first = job.heartbeat_at
        with jobs.heartbeat(job):
            time.sleep(0.4)
        job.refresh_from_db()
        self.assertGreater(job.heartbeat_at, first)


class RecoveryTests(JobCase):
    def test_job_of_a_dead_worker_is_requeued_and_finishes(self):
        job = self.dead()
        self.assertEqual(jobs.recover_stuck(), {"requeued": 1, "failed": 0})
        self.delay.assert_called_once_with(job.pk)
        with mock.patch("analyses.tasks.predict_video", return_value=RESULT):
            run_analysis(job.pk)
        job.refresh_from_db()
        self.assertEqual((job.status, job.attempt), (Status.SUCCESS, 2))

    def test_gives_up_after_repeated_crashes(self):
        """특정 영상이 Worker를 계속 죽이는 경우 끝없이 되풀이하지 않음"""
        job = self.dead(attempt=2)
        self.assertEqual(jobs.recover_stuck(), {"requeued": 0, "failed": 1})
        job.refresh_from_db()
        self.assertEqual(job.status, Status.FAILURE)

    def test_running_job_is_left_alone(self):
        self.make(status=Status.STARTED, attempt=1, heartbeat_at=timezone.now())
        self.assertEqual(jobs.recover_stuck(), {"requeued": 0, "failed": 0})

    def test_interrupted_camera_capture_asks_to_film_again(self):
        """지나간 장면은 다시 찍을 수 없으므로 자동으로 재촬영하지 않음"""
        job = self.dead(input_type="IP_WEBCAM", camera_name="phone")
        jobs.recover_stuck()
        job.refresh_from_db()
        self.assertEqual(job.status, Status.FAILURE)
        self.assertIn("다시 촬영", job.error_message)

    def test_captured_video_is_reused_instead_of_filming_again(self):
        job = self.dead(input_type="IP_WEBCAM", camera_name="phone")
        job.video.save("captured.mp4", ContentFile(b"captured"))
        jobs.recover_stuck()
        with mock.patch("analyses.tasks.capture_clip") as capture, \
             mock.patch("analyses.tasks.predict_video", return_value=RESULT):
            self.assertEqual(run_analysis(job.pk), "SUCCESS")
        capture.assert_not_called()

    def test_message_lost_from_redis_is_registered_again(self):
        self.make(queued_at=timezone.now() - timedelta(minutes=11))
        self.make(queued_at=timezone.now())
        self.assertEqual(jobs.recover_stuck()["requeued"], 1)

    @skipUnless(connection.vendor == "postgresql", "동시 갱신은 PostgreSQL에서만 확인 가능")
    def test_overlapping_recovery_requeues_once(self):
        self.dead()
        in_threads(jobs.recover_stuck, 6)
        self.assertEqual(self.delay.call_count, 1)


class RetentionTests(JobCase):
    def test_old_videos_are_deleted_but_results_stay(self):
        old = self.make(status=Status.SUCCESS, completed_at=timezone.now() - timedelta(days=31))
        new = self.make(status=Status.SUCCESS, completed_at=timezone.now())
        path = old.video.path
        with override_settings(VIDEO_RETENTION_DAYS=0):
            self.assertEqual(jobs.purge_old_videos(), 0)
        with override_settings(VIDEO_RETENTION_DAYS=30):
            self.assertEqual(jobs.purge_old_videos(), 1)
        old.refresh_from_db()
        new.refresh_from_db()
        self.assertFalse(old.video)
        self.assertTrue(new.video)
        self.assertFalse(__import__("os").path.exists(path))
