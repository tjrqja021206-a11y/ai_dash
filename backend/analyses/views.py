"""DRF 분석 작업 API.

POST   /api/v1/analyses/              작업 생성 → DB 저장 완료 후 Celery 등록 → 작업 ID 즉시 반환
GET    /api/v1/analyses/              내 작업 목록 (관리자는 전체)
GET    /api/v1/analyses/{id}/         상태 + 사람별 결과
PATCH  /api/v1/analyses/{id}/         제목·메모만 수정
DELETE /api/v1/analyses/{id}/         작업·사람별 결과·영상 파일 삭제 (처리 중이면 거부)
GET    /api/v1/analyses/{id}/status/  상태만 가볍게 조회 (브라우저 폴링용)
GET    /api/v1/analyses/{id}/video/   원본 영상 (작업 주인과 관리자만, 구간 재생 지원)
GET    /api/v1/analyses/{id}/overlay/ 관절을 그린 영상 (위와 같음)
PATCH  /api/v1/analyses/{id}/people/{track_id}/feedback/  실제 동작 확인 (맞음·틀림 기록)
GET    /api/v1/analyses/cameras/      선택 가능한 카메라 이름 목록
GET    /api/v1/analyses/cameras/{name}/preview/  카메라 현재 화면 + 관절 (JPEG, 실시간 미리보기용)
"""

from django.conf import settings
from django.http import Http404, HttpResponse
from django.shortcuts import get_object_or_404
from django.utils import timezone
from drf_spectacular.types import OpenApiTypes
from drf_spectacular.utils import (
    OpenApiParameter,
    OpenApiResponse,
    extend_schema,
    inline_serializer,
)
from rest_framework import serializers, status, viewsets
from rest_framework.decorators import action
from rest_framework.response import Response

from .camera_capture import CameraError
from .camera_preview import preview_frame
from .jobs import QUEUE_DOWN, TooManyActiveJobs, enqueue, user_slot
from .media_views import protected_file
from .models import AnalysisJob
from .serializers import (
    AnalysisJobCreateSerializer,
    AnalysisJobSerializer,
    AnalysisJobStatusSerializer,
    FeedbackSerializer,
    PersonPredictionSerializer,
)


# API 문서(/api/docs/)에 보여 줄 응답 형식
ACCEPTED = inline_serializer("AnalysisAccepted", {
    "id": serializers.IntegerField(),
    "status": serializers.CharField(),
    "status_url": serializers.CharField(),
})
VIDEO_RESPONSES = {
    (200, "video/mp4"): OpenApiTypes.BINARY,
    (206, "video/mp4"): OpenApiTypes.BINARY,
    404: OpenApiResponse(description="영상이 없거나 내 작업이 아님"),
    416: OpenApiResponse(description="Range 범위가 영상 크기를 벗어남"),
}


class AnalysisJobViewSet(viewsets.ModelViewSet):
    queryset = AnalysisJob.objects.none()  # 문서 생성용. 실제 조회는 get_queryset
    http_method_names = ["get", "post", "patch", "delete", "head", "options"]

    def get_queryset(self):
        queryset = AnalysisJob.objects.select_related("user").prefetch_related("predictions")
        if self.request.user.is_staff:
            return queryset
        # 일반 회원은 본인 작업만 보입니다. 남의 작업 id로 요청하면 404
        return queryset.filter(user=self.request.user)

    def get_serializer_class(self):
        if self.action == "create":
            return AnalysisJobCreateSerializer
        if self.action == "status":
            return AnalysisJobStatusSerializer
        return AnalysisJobSerializer

    @extend_schema(
        summary="분석 접수",
        responses={
            202: ACCEPTED,
            400: OpenApiResponse(description="영상 형식·크기·카메라 이름이 잘못됨"),
            429: OpenApiResponse(description="동시에 맡길 수 있는 작업 수를 넘음"),
            503: OpenApiResponse(description="작업 큐에 연결할 수 없음"),
        },
    )
    def create(self, request, *args, **kwargs):
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        try:
            with user_slot(request.user):
                job = serializer.save(user=request.user, stage="대기열 등록")
        except TooManyActiveJobs:
            return Response(
                {"detail": f"동시에 {settings.MAX_ACTIVE_JOBS_PER_USER}건까지 분석할 수 있습니다. "
                           "진행 중인 분석이 끝난 뒤 다시 시도하세요."},
                status=status.HTTP_429_TOO_MANY_REQUESTS,
                headers={"Retry-After": "10"},
            )
        # 여기서는 DB 저장이 이미 끝났으므로 Worker가 아직 없는 작업을 찾는 일이 생기지 않습니다.
        if not enqueue(job):
            return Response(
                {"id": job.pk, "detail": QUEUE_DOWN}, status=status.HTTP_503_SERVICE_UNAVAILABLE
            )
        return Response(
            {"id": job.pk, "status": job.status, "status_url": f"/api/v1/analyses/{job.pk}/status/"},
            status=status.HTTP_202_ACCEPTED,
        )

    def perform_destroy(self, instance):
        if instance.status == AnalysisJob.Status.STARTED:
            from rest_framework.exceptions import ValidationError

            raise ValidationError("처리 중인 작업은 삭제할 수 없습니다. 완료 후 삭제하세요.")
        files = [instance.video, instance.overlay_video]
        instance.delete()  # PersonPrediction은 CASCADE로 함께 삭제
        for file in files:
            if file:
                file.delete(save=False)

    @extend_schema(summary="원본 영상 (구간 재생 지원)", responses=VIDEO_RESPONSES)
    @action(detail=True, methods=["get"])
    def video(self, request, pk=None):
        return protected_file(request, self.get_object().video)

    @extend_schema(summary="관절을 그린 영상 (구간 재생 지원)", responses=VIDEO_RESPONSES)
    @action(detail=True, methods=["get"])
    def overlay(self, request, pk=None):
        return protected_file(request, self.get_object().overlay_video)

    @extend_schema(
        summary="실제 동작 확인",
        description="예측이 맞으면 같은 동작을, 틀리면 실제 동작을 보냅니다. "
                    "17개에 없는 동작은 NONE, 확인 취소는 빈 값입니다.",
        parameters=[OpenApiParameter("track_id", int, OpenApiParameter.PATH)],
        request=FeedbackSerializer,
        responses=PersonPredictionSerializer,
    )
    @action(detail=True, methods=["patch"], url_path=r"people/(?P<track_id>[0-9]+)/feedback")
    def feedback(self, request, pk=None, track_id=None):
        person = get_object_or_404(self.get_object().predictions, track_id=track_id)
        serializer = FeedbackSerializer(person, data=request.data)
        serializer.is_valid(raise_exception=True)
        chosen = serializer.validated_data["feedback_action"]
        serializer.save(feedback_at=timezone.now() if chosen else None)
        return Response(PersonPredictionSerializer(person).data)

    @action(detail=True, methods=["get"])
    def status(self, request, pk=None):
        return Response(self.get_serializer(self.get_object()).data)

    @extend_schema(
        summary="선택할 수 있는 카메라",
        responses=inline_serializer("Cameras", {
            "cameras": serializers.ListField(child=serializers.CharField()),
            "default_seconds": serializers.IntegerField(),
            "min_seconds": serializers.IntegerField(),
            "max_seconds": serializers.IntegerField(),
        }),
    )
    @action(detail=False, methods=["get"], pagination_class=None)
    def cameras(self, request):
        return Response(
            {
                "cameras": list(settings.ALLOWED_CAMERAS),
                "default_seconds": settings.CAMERA_CAPTURE_SECONDS,
                "min_seconds": settings.CAMERA_MIN_SECONDS,
                "max_seconds": settings.CAMERA_MAX_SECONDS,
            }
        )

    @extend_schema(
        summary="카메라 현재 화면",
        parameters=[OpenApiParameter("name", str, OpenApiParameter.PATH)],
        responses={(200, "image/jpeg"): OpenApiTypes.BINARY,
                   502: OpenApiResponse(description="카메라에 연결할 수 없음")},
    )
    @action(detail=False, methods=["get"], url_path=r"cameras/(?P<name>[^/.]+)/preview")
    def camera_preview(self, request, name=None):
        # 허용 목록의 이름만 받음 → 사용자가 임의 주소로 서버가 요청하게 만들 수 없음
        if name not in settings.ALLOWED_CAMERAS:
            raise Http404("허용된 카메라가 아닙니다.")
        try:
            jpeg, headers = preview_frame(name)
        except CameraError as error:
            return Response({"detail": str(error)}, status=status.HTTP_502_BAD_GATEWAY)
        return HttpResponse(jpeg, content_type="image/jpeg", headers=headers)
