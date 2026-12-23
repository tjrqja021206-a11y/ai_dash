"""작업 상태를 Prometheus 지표로 내보냅니다.

    python manage.py run_exporter --port 9101

웹 서버는 프로세스가 여러 개라 각자 센 숫자가 서로 다릅니다. 그래서 웹 서버 안에 두지 않고,
요청이 올 때마다 DB와 Redis의 실제 값을 읽는 작은 서버를 따로 띄웁니다.
Docker 내부 통신으로만 접근할 수 있고 외부 포트는 열지 않습니다.
"""

import time
from collections import Counter
from datetime import timedelta

import redis
from django.conf import settings
from django.core.management.base import BaseCommand
from django.db import connection
from django.db.models import Min
from django.utils import timezone
from prometheus_client import start_http_server
from prometheus_client.core import REGISTRY, GaugeMetricFamily

from analyses.models import AnalysisJob

Status = AnalysisJob.Status
RECENT = timedelta(minutes=15)
QUANTILES = (0.5, 0.95)


def quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


class JobCollector:
    def collect(self):
        try:
            yield from self.metrics()
        finally:
            connection.close()  # 다음 요청까지 DB 연결을 붙잡고 있지 않음

    def metrics(self):
        now = timezone.now()

        jobs = GaugeMetricFamily("vision_jobs", "상태별 작업 수", labels=["status"])
        counts = Counter(AnalysisJob.objects.order_by().values_list("status", flat=True))
        for status in Status.values:
            jobs.add_metric([status], counts[status])
        yield jobs

        waiting = AnalysisJob.objects.filter(status=Status.PENDING).aggregate(t=Min("created_at"))["t"]
        yield GaugeMetricFamily(
            "vision_oldest_waiting_seconds", "가장 오래 기다린 작업의 대기 시간",
            value=(now - waiting).total_seconds() if waiting else 0,
        )
        yield GaugeMetricFamily(
            "vision_stale_jobs", "생존 신호가 끊겨 복구를 기다리는 작업 수",
            value=AnalysisJob.objects.filter(
                status=Status.STARTED,
                heartbeat_at__lt=now - timedelta(seconds=settings.JOB_STALE_SECONDS),
            ).count(),
        )

        recent = list(
            AnalysisJob.objects.filter(completed_at__gte=now - RECENT)
            .values_list("status", "attempt", "created_at", "started_at", "completed_at")
        )
        done = GaugeMetricFamily("vision_recent_jobs", "최근 15분 동안 끝난 작업 수", labels=["status"])
        finished = Counter(row[0] for row in recent)
        for status in (Status.SUCCESS, Status.FAILURE):
            done.add_metric([status], finished[status])
        yield done
        yield GaugeMetricFamily(
            "vision_recent_recovered_jobs", "최근 15분 동안 다시 처리해 끝낸 작업 수",
            value=sum(1 for row in recent if row[1] > 1 and row[0] == Status.SUCCESS),
        )

        seconds = GaugeMetricFamily(
            "vision_recent_job_seconds", "최근 15분 작업 시간 (wait 대기, work 처리, total 전체)",
            labels=["phase", "quantile"],
        )
        ok = [(c, s, e) for st, _, c, s, e in recent if st == Status.SUCCESS and s]
        phases = {
            "wait": [(s - c).total_seconds() for c, s, _ in ok],
            "work": [(e - s).total_seconds() for _, s, e in ok],
            "total": [(e - c).total_seconds() for c, _, e in ok],
        }
        for phase, values in phases.items():
            for q in QUANTILES:
                if values:
                    seconds.add_metric([phase, str(q)], quantile(values, q))
        yield seconds

        try:
            broker = redis.Redis.from_url(settings.CELERY_BROKER_URL, socket_timeout=2)
            length, up = broker.llen("celery"), 1
        except redis.RedisError:
            length, up = 0, 0
        yield GaugeMetricFamily("vision_queue_up", "작업 큐(Redis)에 연결되면 1", value=up)
        yield GaugeMetricFamily("vision_queue_length", "큐에서 기다리는 메시지 수", value=length)


class Command(BaseCommand):
    help = "작업 상태를 Prometheus 지표로 내보냅니다."

    def add_arguments(self, parser):
        parser.add_argument("--port", type=int, default=9101)

    def handle(self, *args, port, **options):
        REGISTRY.register(JobCollector())
        start_http_server(port)
        self.stdout.write(f"지표 서버 시작: :{port}/metrics")
        while True:
            time.sleep(3600)
