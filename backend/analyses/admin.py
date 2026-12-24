from django.contrib import admin
from django.urls import reverse
from django.utils.html import format_html_join

from .models import AnalysisJob, PersonPrediction


class PersonPredictionInline(admin.TabularInline):
    model = PersonPrediction
    extra = 0
    can_delete = False
    fields = ("track_id", "action_id", "action_label", "confidence", "is_uncertain", "uncertain_reason",
              "window_count", "duration_sec", "mean_keypoint_conf", "feedback_action")
    readonly_fields = fields


@admin.register(AnalysisJob)
class AnalysisJobAdmin(admin.ModelAdmin):
    list_display = ("id", "user", "input_type", "status", "title", "expected_action",
                    "prediction_count", "processing_ms", "created_at")
    list_filter = ("status", "input_type", "model_version", "expected_action", "created_at")
    search_fields = ("user__username", "title", "memo", "camera_name")
    # 영상 주소는 공개하지 않으므로 파일 칸 대신 권한을 확인하는 링크를 보여줌
    exclude = ("video", "overlay_video")
    readonly_fields = ("video_links", "attempt", "queued_at", "heartbeat_at",
                       "celery_task_id", "created_at", "started_at", "completed_at",
                       "processing_ms", "model_version", "video_duration_sec", "video_fps",
                       "result_status", "result_message")
    inlines = [PersonPredictionInline]
    date_hierarchy = "created_at"

    @admin.display(description="영상")
    def video_links(self, obj):
        links = [
            (reverse(f"analyses:analysis-{kind}", args=[obj.pk]), label)
            for kind, label, file in (
                ("video", "원본", obj.video), ("overlay", "관절 표시", obj.overlay_video)
            ) if file
        ]
        return format_html_join(" ", '<a href="{}" target="_blank">{}</a>', links) or "-"

    @admin.display(description="예측 수")
    def prediction_count(self, obj):
        return obj.predictions.count()


@admin.register(PersonPrediction)
class PersonPredictionAdmin(admin.ModelAdmin):
    list_display = ("id", "job", "job_user", "track_id", "action_id", "action_label",
                    "confidence", "is_uncertain", "feedback_action", "created_at")
    list_filter = ("action_id", "is_uncertain", "uncertain_reason", "feedback_action", "job__model_version", "job__input_type", "job__status")
    search_fields = ("job__user__username", "action_label", "job__id")
    list_select_related = ("job__user",)

    @admin.display(description="사용자", ordering="job__user__username")
    def job_user(self, obj):
        return obj.job.user.username
