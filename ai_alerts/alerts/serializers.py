# alerts/serializers.py

import os
from rest_framework import serializers
from .models import Alert, Transcript

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".webm"}
MAX_VIDEO_SIZE_BYTES = 100 * 1024 * 1024  # 100 MB


class AlertSerializer(serializers.ModelSerializer):
    video_url = serializers.SerializerMethodField()
    summary = serializers.SerializerMethodField()

    class Meta:
        model = Alert
        fields = ['id', 'timestamp', 'violations',
                  'camera_id', 'video', 'video_url', 'summary']

    def validate_video(self, value):
        if value is None:
            return value
        ext = os.path.splitext(value.name)[1].lower()
        if ext not in ALLOWED_VIDEO_EXTENSIONS:
            raise serializers.ValidationError(
                f"Unsupported video format '{ext}'. Allowed: {', '.join(sorted(ALLOWED_VIDEO_EXTENSIONS))}."
            )
        if value.size > MAX_VIDEO_SIZE_BYTES:
            raise serializers.ValidationError("Video file exceeds 100 MB limit.")
        return value

    def get_video_url(self, obj):
        """Return the video URL only if the underlying file exists in storage."""
        if obj.video and obj.video.name and obj.video.storage.exists(obj.video.name):
            return obj.video.url
        return None

    def get_summary(self, obj):
        """Retrieve the latest associated transcript summary for this alert."""
        transcripts = list(obj.transcript_set.all())
        return transcripts[0].summary if transcripts else "No summary available."



class TranscriptSerializer(serializers.ModelSerializer):
    class Meta:
        model = Transcript
        fields = '__all__'
