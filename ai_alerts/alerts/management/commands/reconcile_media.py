import os
from pathlib import Path
from django.conf import settings
from django.core.management.base import BaseCommand
from alerts.models import Alert


class Command(BaseCommand):
    help = "Report (and optionally clean up) mismatches between Alert DB rows and MEDIA_ROOT files."

    def add_arguments(self, parser):
        parser.add_argument(
            "--delete-orphans",
            action="store_true",
            help="Delete files in MEDIA_ROOT not referenced by any Alert row.",
        )

    def handle(self, *args, **options):
        media_root = Path(settings.MEDIA_ROOT)
        alerts = list(Alert.objects.all())

        missing_files = []
        referenced_names = set()
        for alert in alerts:
            if not alert.video or not alert.video.name:
                missing_files.append((alert.id, "<empty>"))
            else:
                referenced_names.add(alert.video.name)
                if not alert.video.storage.exists(alert.video.name):
                    missing_files.append((alert.id, alert.video.name))

        no_transcript_count = Alert.objects.filter(transcript__isnull=True).count()

        disk_files = set()
        if media_root.exists():
            for root, _, files in os.walk(media_root):
                for fname in files:
                    rel = os.path.relpath(os.path.join(root, fname), media_root).replace("\\", "/")
                    disk_files.add(rel)

        orphan_files = sorted(disk_files - referenced_names)

        self.stdout.write(f"Total alerts: {len(alerts)}")
        self.stdout.write(f"Alerts missing video file: {len(missing_files)}")
        self.stdout.write(f"Alerts without transcript: {no_transcript_count}")
        self.stdout.write(f"Orphan files in MEDIA_ROOT: {len(orphan_files)}")
        for name in orphan_files:
            self.stdout.write(f"  - {name}")

        if options["delete_orphans"] and orphan_files:
            for name in orphan_files:
                target = media_root / name
                if target.is_file():
                    target.unlink()
                    self.stdout.write(self.style.WARNING(f"Deleted orphan: {name}"))
