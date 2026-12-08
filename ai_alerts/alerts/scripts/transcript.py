import os
import time
import threading
import traceback

# Force Hugging Face cache to the user's home folder to avoid permission errors on system folders
home_dir = os.path.expanduser("~")
os.environ["HF_HOME"] = os.path.join(home_dir, ".cache", "huggingface")

import cv2
import torch
from PIL import Image
from transformers import AutoModelForMultimodalLM, AutoProcessor
from transformers.video_utils import VideoMetadata
from alerts.models import Transcript

# Configuration: Number of frames to sample from the clip for VLM analysis.
# 10-12 frames is a sweet spot for balance between temporal detail and speed on CPU.
NUM_SAMPLES = 10
RETRY_COOLDOWN_SECONDS = 60

_processor = None
_caption_model = None
_last_failure_time = 0.0
_last_failure_reason = ""
_load_lock = threading.Lock()
_inference_lock = threading.Lock()


def load_vlm():
    global _processor, _caption_model, _last_failure_time, _last_failure_reason
    if _processor is not None and _caption_model is not None:
        return _processor, _caption_model

    if _last_failure_time and (time.monotonic() - _last_failure_time) < RETRY_COOLDOWN_SECONDS:
        return None, None

    # Double-checked locking to prevent race condition between threads
    with _load_lock:
        if _processor is None or _caption_model is None:
            if _last_failure_time and (time.monotonic() - _last_failure_time) < RETRY_COOLDOWN_SECONDS:
                return None, None
            try:
                caption_model_name = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
                print(f"[Transcript] Lazily loading modern video VLM '{caption_model_name}'...")

                _processor = AutoProcessor.from_pretrained(caption_model_name)
                _caption_model = AutoModelForMultimodalLM.from_pretrained(
                    caption_model_name,
                    dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                ).to("cuda" if torch.cuda.is_available() else "cpu")

                _last_failure_time = 0.0
                _last_failure_reason = ""
                print("[Transcript] Video VLM model loaded successfully.")
            except Exception as e:
                print("[Transcript] FATAL ERROR: Could not load the Video VLM model.")
                print(f"[Transcript] Details: {e}\n{traceback.format_exc()}")
                _processor, _caption_model = None, None
                _last_failure_time = time.monotonic()
                _last_failure_reason = str(e)

    return _processor, _caption_model


def preload_vlm_async():
    """
    Spawns a background thread to load the VLM model if it is not already loaded.
    This runs concurrently while the video frames are being buffered.
    """
    if (_processor is None or _caption_model is None) and (
        not _last_failure_time or (time.monotonic() - _last_failure_time) >= RETRY_COOLDOWN_SECONDS
    ):
        print("[Transcript] Preloading VLM model asynchronously in background thread...")
        thread = threading.Thread(target=load_vlm, daemon=True)
        thread.start()


def generate_transcript(alert, video_path_or_frames, duration_seconds=None):
    if isinstance(video_path_or_frames, list):
        print(f"[Transcript] Processing {len(video_path_or_frames)} raw frames directly from memory...")
    else:
        print(f"[Transcript] Processing video from disk: {video_path_or_frames}")

    processor, caption_model = load_vlm()
    if caption_model is None:
        reason = f" ({_last_failure_reason})" if _last_failure_reason else ""
        Transcript.objects.create(
            alert=alert,
            summary=f"Automated summary failed: AI model could not be loaded{reason}.",
        )
        return

    frames = []
    source_duration = duration_seconds

    if isinstance(video_path_or_frames, list):
        raw_frames = video_path_or_frames
        frame_count = len(raw_frames)
        if frame_count == 0:
            Transcript.objects.create(alert=alert, summary="No frames available in video.")
            return

        # Sample frames for inference
        num_samples = min(NUM_SAMPLES, frame_count)
        for i in range(num_samples):
            frame_index = i * frame_count // num_samples
            frame = raw_frames[frame_index]
            pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            frames.append(pil_img)
    else:
        video_path = video_path_or_frames
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            Transcript.objects.create(alert=alert, summary="Failed to open video file for analysis.")
            return

        try:
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            file_fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
            if source_duration is None and frame_count > 0 and file_fps > 0:
                source_duration = frame_count / file_fps
            if frame_count == 0:
                Transcript.objects.create(alert=alert, summary="No frames available in video.")
                return

            # Sample frames for inference
            num_samples = min(NUM_SAMPLES, frame_count)
            for i in range(num_samples):
                frame_index = i * frame_count // num_samples
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ret, frame = cap.read()
                if not ret:
                    continue
                pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                frames.append(pil_img)
        finally:
            cap.release()

    if not frames:
        Transcript.objects.create(alert=alert, summary="Failed to extract readable frames.")
        return

    try:
        # Ground prompt with the specific violation categories detected by YOLO to improve VLM quality
        violations_str = alert.violations if alert.violations else "safety violation"
        prompt_text = (
            f"This safety surveillance clip recorded a compliance violation: {violations_str}. "
            "Write a concise, professional safety report describing what the worker is doing, "
            "what they are wearing (and missing), and the nature of the safety violation. "
            "Do not write a frame-by-frame list or repeat sentences. Keep it under three sentences."
        )

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "video"},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]

        # Use the chat template to format the prompt cleanly
        prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
        effective_fps = (
            max(len(frames) / source_duration, 0.5)
            if source_duration and source_duration > 0
            else 1.0
        )
        video_meta = [
            VideoMetadata(
                total_num_frames=len(frames),
                fps=effective_fps,
                frames_indices=list(range(len(frames))),
            )
        ]

        # SINGLE forward pass for the entire timeline, passing the frames as videos=[[frames]]
        with _inference_lock:
            inputs = processor(
                text=prompt,
                videos=[[frames]],
                video_metadata=video_meta,
                return_tensors="pt",
            ).to(caption_model.device)

            with torch.no_grad():
                output_ids = caption_model.generate(
                    **inputs,
                    max_new_tokens=100,
                    do_sample=False,
                    repetition_penalty=1.2,
                    no_repeat_ngram_size=3,
                )

        # Trim out the user prompt from the answer string
        generated_text = processor.decode(
            output_ids[0][inputs["input_ids"].shape[-1]:],
            skip_special_tokens=True,
        ).strip()
        summary = f"Analysis of the event shows: {generated_text}"

    except Exception as e:
        print(f"[Transcript] FATAL ERROR during native video analysis.\nDetails: {e}\n{traceback.format_exc()}")
        summary = "A safety violation was recorded, but processing the timeline failed."

    Transcript.objects.create(alert=alert, summary=summary)
    print(f"[Transcript] Saved transcript for Alert {alert.id}: {summary}")