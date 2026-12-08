from pathlib import Path
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from rest_framework import status
from rest_framework.test import APIClient
import yaml

from .models import Alert, Transcript
from .serializers import AlertSerializer


class DataYamlTests(TestCase):
    def test_data_yaml_has_contiguous_class_indices(self):
        repo_root = Path(__file__).resolve().parents[2]
        data_yaml = repo_root / "data.yaml"
        config = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
        nc = config["nc"]
        names = config["names"]
        self.assertEqual(len(names), nc)
        self.assertEqual(sorted(names.keys()), list(range(nc)))


@override_settings(MEDIA_ROOT=Path(__file__).resolve().parent / "_test_media")
class AlertSerializerTests(TestCase):
    def test_video_url_is_none_when_file_missing(self):
        alert = Alert.objects.create(violations="NO-Hardhat", camera_id="Camera_1", video="missing.mp4")
        data = AlertSerializer(alert).data
        self.assertIsNone(data["video_url"])
        self.assertEqual(data["summary"], "No summary available.")

    def test_video_url_and_summary_when_present(self):
        uploaded = SimpleUploadedFile("clip.mp4", b"fake-mp4-bytes", content_type="video/mp4")
        alert = Alert.objects.create(violations="NO-Mask", camera_id="Camera_1", video=uploaded)
        Transcript.objects.create(alert=alert, summary="Worker missing mask.")
        try:
            data = AlertSerializer(alert).data
            self.assertIsNotNone(data["video_url"])
            self.assertEqual(data["summary"], "Worker missing mask.")
        finally:
            alert.delete()


class AlertApiPermissionsAndFilteringTests(TestCase):
    def setUp(self):
        self.client = APIClient()
        self.alert1 = Alert.objects.create(violations="NO-Hardhat", camera_id="Camera_1")
        self.alert2 = Alert.objects.create(violations="NO-Mask", camera_id="Camera_2")
        Transcript.objects.create(alert=self.alert2, summary="Worker near excavator without mask.")

    def test_anonymous_read_allowed_and_write_denied(self):
        get_resp = self.client.get("/api/alerts/")
        self.assertEqual(get_resp.status_code, status.HTTP_200_OK)
        self.assertEqual(get_resp.data["count"], 2)

        post_resp = self.client.post("/api/alerts/", {"violations": "NO-Hardhat", "camera_id": "Camera_1"})
        self.assertIn(post_resp.status_code, (status.HTTP_401_UNAUTHORIZED, status.HTTP_403_FORBIDDEN))

        del_resp = self.client.delete(f"/api/alerts/{self.alert1.id}/")
        self.assertIn(del_resp.status_code, (status.HTTP_401_UNAUTHORIZED, status.HTTP_403_FORBIDDEN))

    def test_search_filtering(self):
        resp = self.client.get("/api/alerts/?q=excavator")
        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        self.assertEqual(resp.data["count"], 1)
        self.assertEqual(resp.data["results"][0]["id"], self.alert2.id)
