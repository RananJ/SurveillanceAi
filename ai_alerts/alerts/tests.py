from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np
import torch
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from rest_framework import status
from rest_framework.test import APIClient
import yaml

from .models import Alert, Transcript
from .scripts.transcript import generate_transcript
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


class TranscriptGenerationTests(TestCase):
    def test_generate_transcript_passes_valid_video_metadata_and_nesting(self):
        alert = Alert.objects.create(violations="NO-Hardhat", camera_id="Camera_1")
        dummy_frames = [np.zeros((32, 32, 3), dtype=np.uint8) for _ in range(4)]

        mock_processor = MagicMock()
        mock_processor.apply_chat_template.return_value = "<prompt>"
        mock_processor.return_value = MagicMock(
            to=MagicMock(return_value={"input_ids": torch.tensor([[1, 2, 3]])})
        )
        mock_processor.decode.return_value = "Worker is missing a hardhat."

        mock_model = MagicMock()
        mock_model.device = torch.device("cpu")
        mock_model.generate.return_value = torch.tensor([[1, 2, 3, 4, 5]])

        with patch("alerts.scripts.transcript.load_vlm", return_value=(mock_processor, mock_model)):
            generate_transcript(alert, dummy_frames, duration_seconds=4.0)

        call_kwargs = mock_processor.call_args.kwargs
        self.assertEqual(len(call_kwargs["videos"]), 1)
        self.assertEqual(len(call_kwargs["videos"][0]), 1)
        self.assertEqual(len(call_kwargs["videos"][0][0]), 4)

        meta = call_kwargs["video_metadata"][0]
        self.assertEqual(meta.total_num_frames, 4)
        self.assertEqual(meta.frames_indices, [0, 1, 2, 3])
        self.assertEqual(meta.timestamps, [0.0, 1.0, 2.0, 3.0])

        transcript = Transcript.objects.get(alert=alert)
        self.assertEqual(transcript.summary, "Analysis of the event shows: Worker is missing a hardhat.")
