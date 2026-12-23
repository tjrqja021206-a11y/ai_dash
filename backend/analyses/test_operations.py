"""운영에 필요한 화면 시험: 지표, API 문서"""

from datetime import timedelta
from unittest import mock

import redis
from django.contrib.auth.models import User
from django.core.management import call_command
from django.test import TestCase
from django.utils import timezone

from .management.commands.run_exporter import JobCollector, quantile
from .models import AnalysisJob

Status = AnalysisJob.Status


class ExporterTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user("user")
        self.now = timezone.now()

    def make(self, ago=0, **fields):
        job = AnalysisJob.objects.create(user=self.user, input_type="UPLOAD", **fields)
        AnalysisJob.objects.filter(pk=job.pk).update(created_at=self.now - timedelta(seconds=ago))

    def scrape(self, length=7):
        with mock.patch("redis.Redis.from_url") as client, \
             mock.patch("analyses.management.commands.run_exporter.connection"):
            if isinstance(length, Exception):
                client.return_value.llen.side_effect = length
            else:
                client.return_value.llen.return_value = length
            return {
                (s.name, *s.labels.values()): s.value
                for metric in JobCollector().collect() for s in metric.samples
            }

    def test_values_match_the_database(self):
        self.make(ago=90, status=Status.PENDING)
        self.make(ago=20, status=Status.PENDING)
        self.make(status=Status.STARTED, heartbeat_at=self.now - timedelta(minutes=5))
        self.make(ago=30, status=Status.SUCCESS, attempt=2,
                  started_at=self.now - timedelta(seconds=20), completed_at=self.now)
        self.make(ago=30, status=Status.FAILURE, completed_at=self.now)
        self.make(status=Status.FAILURE, completed_at=self.now - timedelta(hours=1))

        values = self.scrape()
        self.assertEqual(values["vision_jobs", "PENDING"], 2)
        self.assertEqual(values["vision_jobs", "FAILURE"], 2)
        self.assertAlmostEqual(values["vision_oldest_waiting_seconds",], 90, delta=5)
        self.assertEqual(values["vision_stale_jobs",], 1)
        self.assertEqual(values["vision_recent_jobs", "FAILURE"], 1)  # 1시간 전 실패는 빠짐
        self.assertEqual(values["vision_recent_recovered_jobs",], 1)
        self.assertAlmostEqual(values["vision_recent_job_seconds", "wait", "0.95"], 10, delta=2)
        self.assertAlmostEqual(values["vision_recent_job_seconds", "work", "0.95"], 20, delta=2)
        self.assertEqual((values["vision_queue_up",], values["vision_queue_length",]), (1, 7))

    def test_redis_down_is_reported_not_raised(self):
        values = self.scrape(redis.ConnectionError("down"))
        self.assertEqual(values["vision_queue_up",], 0)

    def test_quantile(self):
        self.assertEqual(quantile([3, 1, 2], 0.5), 2)
        self.assertEqual(quantile(list(range(100)), 0.95), 95)


class ApiDocsTests(TestCase):
    def test_schema_has_no_warnings(self):
        call_command("spectacular", "--validate", "--fail-on-warn", file="/dev/null")

    def test_docs_need_login(self):
        self.assertEqual(self.client.get("/api/docs/").status_code, 403)
        self.client.force_login(User.objects.create_user("user"))
        self.assertEqual(self.client.get("/api/docs/").status_code, 200)
