import math
import os
import platform
import queue
import sys
import threading
import time
import uuid
from collections import deque
from datetime import datetime

import cv2
import django
from django.core.files import File
from django.db import close_old_connections, connection
from ultralytics import YOLO

VIOLATION_CLASSES = {"NO-Hardhat", "NO-Safety Vest", "NO-Mask"}
CAMERA_ID = os.environ.get("SURVEILLANCE_CAMERA_ID", "Camera_1")
CONF_THRESHOLD = float(os.environ.get("YOLO_CONF_THRESHOLD", "0.35"))
CONSECUTIVE_FRAMES_REQUIRED = int(os.environ.get("VIOLATION_CONSECUTIVE_FRAMES", "2"))
MAX_BUFFER_WIDTH = int(os.environ.get("MAX_BUFFER_WIDTH", "1280"))
PRE_ROLL_SECONDS = 2
POST_ROLL_SECONDS = 8
COOLDOWN_SECONDS = 15


def _sanitize_fps(raw_fps):
    if raw_fps is None or not math.isfinite(raw_fps) or raw_fps < 1.0 or raw_fps > 120.0:
        return 24.0
    return float(raw_fps)


def _resize_for_buffer(frame, max_width=MAX_BUFFER_WIDTH):
    height, width = frame.shape[:2]
    if width <= max_width:
        return frame.copy()
    scale = max_width / float(width)
    new_size = (max_width, max(1, int(height * scale)))
    return cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)


def _open_video_writer(filepath, fps, frame_size):
    """Open a browser-compatible H.264 writer on Windows (MSMF) with cross-platform fallbacks."""
    candidates = []
    if platform.system() == "Windows":
        candidates.append((cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*"avc1")))
    candidates.extend([
        (cv2.CAP_ANY, cv2.VideoWriter_fourcc(*"avc1")),
        (cv2.CAP_ANY, cv2.VideoWriter_fourcc(*"mp4v")),
    ])

    for backend, fourcc in candidates:
        writer = (
            cv2.VideoWriter(filepath, fourcc, fps, frame_size)
            if backend == cv2.CAP_ANY
            else cv2.VideoWriter(filepath, backend, fourcc, fps, frame_size)
        )
        if writer.isOpened():
            return writer
        writer.release()

    raise RuntimeError(f"Could not open OpenCV VideoWriter for {filepath}")


def save_alert_and_process(all_frames, fps, frame_size, video_dir, detected_violations, duration_seconds=None):
    """
    Writes the violation clip to a temporary MP4, creates the Alert DB record,
    generates the SmolVLM transcript, and always cleans up the temp file.
    """
    if not all_frames:
        return

    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = f"violation_{timestamp_str}_{uuid.uuid4().hex[:6]}.mp4"
    filepath = os.path.join(video_dir, filename)

    close_old_connections()
    try:
        print(f"[THREAD] Saving {len(all_frames)} frames to {filename} at {fps:.2f} FPS...")
        out = _open_video_writer(filepath, fps, frame_size)
        try:
            for frame in all_frames:
                out.write(frame)
        finally:
            out.release()
        print(f"[THREAD] Video saved: {filename}")

        from alerts.models import Alert
        from alerts.scripts.transcript import generate_transcript

        with open(filepath, "rb") as f:
            alert = Alert.objects.create(
                violations=", ".join(sorted(detected_violations)),
                camera_id=CAMERA_ID,
                video=File(f, name=filename),
            )
        print(f"[THREAD] Alert saved to database: {filename}")
        generate_transcript(alert, all_frames, duration_seconds=duration_seconds)
    except Exception as exc:
        print(f"[THREAD] Failed to process alert {filename}: {exc}")
    finally:
        if os.path.exists(filepath):
            try:
                os.remove(filepath)
                print(f"[THREAD] Cleaned up temporary file: {filepath}")
            except Exception as e:
                print(f"[THREAD] Could not remove temporary file {filepath}: {e}")
        connection.close()


def _alert_worker(alert_queue):
    while True:
        item = alert_queue.get()
        if item is None:
            alert_queue.task_done()
            break
        try:
            save_alert_and_process(*item)
        finally:
            alert_queue.task_done()


def run():
    # --- Django setup ---
    current_script_dir = os.path.dirname(os.path.abspath(__file__))
    alerts_dir = os.path.dirname(current_script_dir)
    django_root = os.path.dirname(alerts_dir)
    project_root = os.path.dirname(django_root)

    if django_root not in sys.path:
        sys.path.insert(0, django_root)

    VIDEO_DIR = os.path.join(alerts_dir, "violations")
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "alertsite.settings")
    django.setup()

    global CAMERA_ID, CONF_THRESHOLD, CONSECUTIVE_FRAMES_REQUIRED, MAX_BUFFER_WIDTH
    CAMERA_ID = os.environ.get("SURVEILLANCE_CAMERA_ID", "Camera_1")
    CONF_THRESHOLD = float(os.environ.get("YOLO_CONF_THRESHOLD", "0.35"))
    CONSECUTIVE_FRAMES_REQUIRED = int(os.environ.get("VIOLATION_CONSECUTIVE_FRAMES", "2"))
    MAX_BUFFER_WIDTH = int(os.environ.get("MAX_BUFFER_WIDTH", "1280"))

    MODEL_PATH = os.path.join(project_root, "ai_alerts", "models", "best.pt")
    print(f"[RUNSCRIPT] Loading YOLO model from: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)

    video_source = os.environ.get("VIDEO_SOURCE", "0")
    if video_source.isdigit():
        video_source = int(video_source)

    print(f"[RUNSCRIPT] Opening video source: {video_source}")
    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {video_source}")

    fps = _sanitize_fps(cap.get(cv2.CAP_PROP_FPS))
    os.makedirs(VIDEO_DIR, exist_ok=True)

    frame_buffer = deque(maxlen=max(1, int(fps * PRE_ROLL_SECONDS)))
    alert_queue = queue.Queue()
    worker_thread = threading.Thread(target=_alert_worker, args=(alert_queue,), daemon=False)
    worker_thread.start()

    last_alert_time = 0.0
    consecutive_violation_frames = 0
    recording_buffer = None
    recording_violations = set()
    recording_start_time = 0.0

    print("[RUNSCRIPT] run() started. Press 'q' to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            buffered_frame = _resize_for_buffer(frame)
            frame_buffer.append(buffered_frame)

            results = model(frame, conf=CONF_THRESHOLD, verbose=False)
            detected_violations = set()

            for box in results[0].boxes:
                cls_id = int(box.cls[0])
                label = model.names[cls_id]
                if label in VIOLATION_CLASSES:
                    detected_violations.add(label)

            if recording_buffer is not None:
                recording_buffer.append(buffered_frame)
                recording_violations.update(detected_violations)
                elapsed_post = time.monotonic() - recording_start_time
                if elapsed_post >= POST_ROLL_SECONDS:
                    total_duration = PRE_ROLL_SECONDS + elapsed_post
                    clip_fps = _sanitize_fps(len(recording_buffer) / max(total_duration, 0.5))
                    frame_size = (recording_buffer[0].shape[1], recording_buffer[0].shape[0])
                    alert_queue.put((
                        recording_buffer,
                        clip_fps,
                        frame_size,
                        VIDEO_DIR,
                        set(recording_violations),
                        total_duration,
                    ))
                    recording_buffer = None
                    recording_violations = set()
            else:
                if detected_violations:
                    consecutive_violation_frames += 1
                else:
                    consecutive_violation_frames = 0

                now = time.monotonic()
                if (
                    consecutive_violation_frames >= CONSECUTIVE_FRAMES_REQUIRED
                    and (now - last_alert_time) > COOLDOWN_SECONDS
                ):
                    last_alert_time = now
                    consecutive_violation_frames = 0
                    print("[ALERT] Violations detected. Buffering post-violation frames in main loop...")

                    from alerts.scripts.transcript import preload_vlm_async
                    preload_vlm_async()

                    recording_buffer = list(frame_buffer)
                    recording_violations = set(detected_violations)
                    recording_start_time = time.monotonic()

            annotated_frame = results[0].plot()
            cv2.imshow("YOLOv11 Detection", annotated_frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        print("[RUNSCRIPT] KeyboardInterrupt received. Exiting...")
    finally:
        print("[RUNSCRIPT] Releasing camera resources...")
        cap.release()
        cv2.destroyAllWindows()

        if recording_buffer:
            print(f"[SHUTDOWN] Queueing active recording of {len(recording_buffer)} frames...")
            elapsed = max(time.monotonic() - recording_start_time, 0.1)
            total_duration = PRE_ROLL_SECONDS + elapsed
            clip_fps = _sanitize_fps(len(recording_buffer) / total_duration)
            frame_size = (recording_buffer[0].shape[1], recording_buffer[0].shape[0])
            alert_queue.put((
                recording_buffer,
                clip_fps,
                frame_size,
                VIDEO_DIR,
                set(recording_violations),
                total_duration,
            ))

        print("[SHUTDOWN] Waiting for queued alerts and SmolVLM transcripts to finish...")
        alert_queue.put(None)
        worker_thread.join()
        print("[SHUTDOWN] All queued alerts processed cleanly.")


if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    django_dir = os.path.dirname(os.path.dirname(current_dir))
    if django_dir not in sys.path:
        sys.path.insert(0, django_dir)
    run()
