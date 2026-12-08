from django.contrib import admin
from .models import Alert, Transcript


@admin.register(Alert)
class AlertAdmin(admin.ModelAdmin):
    list_display = ("id", "timestamp", "camera_id", "violations", "video")
    list_filter = ("camera_id", "timestamp")
    search_fields = ("violations", "camera_id", "video")
    ordering = ("-timestamp",)


@admin.register(Transcript)
class TranscriptAdmin(admin.ModelAdmin):
    list_display = ("id", "alert", "timestamp", "summary")
    list_filter = ("timestamp",)
    search_fields = ("summary", "alert__violations")
    ordering = ("-timestamp",)
