# alerts/views.py

from django.db.models import Q
from django.shortcuts import render
from rest_framework import permissions, viewsets
from .serializers import AlertSerializer, TranscriptSerializer
from .models import Alert, Transcript
import logging

# Get an instance of a logger for better debugging
logger = logging.getLogger(__name__)

# --- Primary API View ---


class AlertViewSet(viewsets.ModelViewSet):
    """
    This is now the single source of truth for all API logic.
    It handles creating, listing, retrieving, updating, and deleting alerts.
    """
    permission_classes = [permissions.IsAuthenticatedOrReadOnly]
    serializer_class = AlertSerializer

    def get_queryset(self):
        queryset = (
            Alert.objects
            .prefetch_related("transcript_set")
            .order_by("-timestamp")
        )
        params = self.request.query_params
        q = params.get("q", "").strip()
        camera = params.get("camera", "").strip()
        violation = params.get("violation", "").strip()

        if q:
            queryset = queryset.filter(
                Q(violations__icontains=q)
                | Q(camera_id__icontains=q)
                | Q(transcript__summary__icontains=q)
            ).distinct()
        if camera:
            queryset = queryset.filter(camera_id__icontains=camera)
        if violation:
            queryset = queryset.filter(violations__icontains=violation)
        return queryset

    # Optional: Override the create method to add logging
    def perform_create(self, serializer):
        serializer.save()
        logger.info(f"[API] Alert created via ViewSet: {serializer.instance}")

# --- UI Views ---


def dashboard(request):
    """Renders the main dashboard page."""
    return render(request, 'dashboard.html')


class TranscriptViewSet(viewsets.ModelViewSet):
    permission_classes = [permissions.IsAuthenticatedOrReadOnly]
    queryset = Transcript.objects.all()
    serializer_class = TranscriptSerializer
