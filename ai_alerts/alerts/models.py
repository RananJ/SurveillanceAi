from django.db import models
from django.db.models.signals import post_delete
from django.dispatch import receiver


class Alert(models.Model):
    timestamp = models.DateTimeField(auto_now_add=True, db_index=True)
    # stores list like "NO-Hardhat, NO-Safety Vest"
    violations = models.TextField(blank=True, null=True)

    camera_id = models.CharField(max_length=100, blank=True, null=True, db_index=True)
    video = models.FileField(upload_to="", blank=True, null=True)

    def __str__(self):
        return f"Alert {self.id}: {self.violations} at {self.timestamp.strftime('%Y-%m-%d %H:%M')}"


class Transcript(models.Model):
    alert = models.ForeignKey(Alert, on_delete=models.CASCADE)
    timestamp = models.DateTimeField(auto_now_add=True)
    summary = models.TextField(blank=True, null=True)

    class Meta:
        ordering = ["-timestamp"]

    def __str__(self):
        return f"Transcript for Alert {self.alert_id} at {self.timestamp.strftime('%Y-%m-%d %H:%M')}"


@receiver(post_delete, sender=Alert)
def delete_alert_video_file(sender, instance, **kwargs):
    if instance.video and instance.video.name:
        storage = instance.video.storage
        if storage.exists(instance.video.name):
            storage.delete(instance.video.name)

