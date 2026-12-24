"""HTML 화면: 사용자 분석 화면과 관리자 전용 대시보드."""

from django.conf import settings
from django.contrib.auth.decorators import login_required, user_passes_test
from django.db.models import Avg, Count, F, Q
from django.shortcuts import render

from .actions import ACTIONS, NOT_LISTED
from .models import AnalysisJob, PersonPrediction


@login_required
def index(request):
    return render(
        request,
        "analyses/index.html",
        {
            "actions": ACTIONS,
            "cameras": list(settings.ALLOWED_CAMERAS),
            "capture_seconds": settings.CAMERA_CAPTURE_SECONDS,
            "min_seconds": settings.CAMERA_MIN_SECONDS,
            "max_seconds": settings.CAMERA_MAX_SECONDS,
            "uncertain_threshold": settings.UNCERTAIN_THRESHOLD,
        },
    )


# 맞은 예측: 답한 동작이 실제와 같거나, "17개에 없는 동작"이라고 했는데 실제로도 없던 경우
_UNKNOWN = Q(uncertain_reason=PersonPrediction.Reason.UNKNOWN_ACTION)
CORRECT = (~_UNKNOWN & Q(feedback_action=F("action_id"))) | (_UNKNOWN & Q(feedback_action=NOT_LISTED))


def model_quality():
    """모델 버전별 예측 수, '불확실' 비율, 사용자가 확인한 결과의 정답률"""
    rows = (
        PersonPrediction.objects.values(version=F("job__model_version"))
        .annotate(
            total=Count("id"),
            uncertain=Count("id", filter=Q(is_uncertain=True)),
            checked=Count("id", filter=~Q(feedback_action="")),
            correct=Count("id", filter=CORRECT),
        )
        .order_by("-total")
    )
    return [
        {
            **row,
            "version": row["version"] or "기록 전",
            "uncertain_pct": round(100 * row["uncertain"] / row["total"]),
            "accuracy_pct": round(100 * row["correct"] / row["checked"]) if row["checked"] else None,
        }
        for row in rows
    ]


def _is_staff(user):
    return user.is_active and user.is_staff


@login_required
@user_passes_test(_is_staff, login_url="login")
def dashboard(request):
    """모든 숫자는 PostgreSQL의 실제 데이터를 Django ORM으로 집계한 값입니다."""
    # "17개에 없는 동작"은 가장 비슷한 동작(action_id)이 아니라 따로 셈
    action_counts = dict(
        PersonPrediction.objects.exclude(_UNKNOWN).values_list("action_id").annotate(n=Count("id"))
    )
    action_counts[NOT_LISTED] = PersonPrediction.objects.filter(_UNKNOWN).count()
    status_counts = dict(AnalysisJob.objects.values_list("status").annotate(n=Count("id")))
    input_counts = dict(AnalysisJob.objects.values_list("input_type").annotate(n=Count("id")))
    avg_ms = AnalysisJob.objects.filter(status=AnalysisJob.Status.SUCCESS).aggregate(
        avg=Avg("processing_ms")
    )["avg"]

    chart_data = {
        "actions": {
            "labels": [*(f"{aid} {name}" for aid, _, name in ACTIONS), "17개에 없는 동작"],
            "values": [action_counts.get(aid, 0) for aid in [*(a[0] for a in ACTIONS), NOT_LISTED]],
        },
        "status": {
            "labels": [label for _, label in AnalysisJob.Status.choices],
            "keys": [key for key, _ in AnalysisJob.Status.choices],
            "values": [status_counts.get(key, 0) for key, _ in AnalysisJob.Status.choices],
        },
        "input": {
            "labels": [label for _, label in AnalysisJob.InputType.choices],
            "values": [input_counts.get(key, 0) for key, _ in AnalysisJob.InputType.choices],
        },
    }
    context = {
        "chart_data": chart_data,
        "model_quality": model_quality(),
        "total_jobs": sum(status_counts.values()),
        "total_predictions": sum(action_counts.values()),
        "success_jobs": status_counts.get(AnalysisJob.Status.SUCCESS, 0),
        "failure_jobs": status_counts.get(AnalysisJob.Status.FAILURE, 0),
        "avg_seconds": round(avg_ms / 1000, 1) if avg_ms else None,
        "recent_jobs": AnalysisJob.objects.select_related("user")
        .annotate(n_pred=Count("predictions"))
        .order_by("-created_at")[:15],
    }
    return render(request, "analyses/dashboard.html", context)
