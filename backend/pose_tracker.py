import cv2
import numpy as np
import mediapipe as mp
from pathlib import Path
from dataclasses import dataclass, field
from typing import Callable, Optional

LANDMARK_NAMES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear", "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_pinky", "right_pinky",
    "left_index", "right_index", "left_thumb", "right_thumb",
    "left_hip", "right_hip", "left_knee", "right_knee",
    "left_ankle", "right_ankle", "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
]

SIMPLIFIED_GROUPS = {
    "head":       {"landmarks": [0], "label": "Głowa (nos)"},
    "left_hand":  {"landmarks": [15], "label": "Lewa dłoń"},
    "right_hand": {"landmarks": [16], "label": "Prawa dłoń"},
    "hands":      {"landmarks": [15, 16], "label": "Obie dłonie (średnia)"},
    "left_foot":  {"landmarks": [27], "label": "Lewa stopa"},
    "right_foot": {"landmarks": [28], "label": "Prawa stopa"},
    "feet":       {"landmarks": [27, 28], "label": "Obie stopy (średnia)"},
    "hips":       {"landmarks": [23, 24], "label": "Biodra (średnia)"},
    "left_knee":  {"landmarks": [25], "label": "Lewe kolano"},
    "right_knee": {"landmarks": [26], "label": "Prawe kolano"},
}

MODEL_DIR = Path(__file__).parent.parent / "models"
MODEL_HEAVY = MODEL_DIR / "pose_landmarker_heavy.task"
MODEL_LITE = MODEL_DIR / "pose_landmarker_lite.task"


@dataclass
class FrameLandmarks:
    frame_idx: int
    timestamp_ms: float
    landmarks: list


@dataclass
class TrackingResult:
    video_id: str
    fps: float
    frame_count: int
    duration_ms: float
    width: int
    height: int
    frames: list = field(default_factory=list)


class PoseTracker:
    def __init__(self, use_heavy: bool = False,
                 min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5):
        model_path = MODEL_HEAVY if use_heavy else MODEL_LITE
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}. "
                f"Download from https://developers.google.com/mediapipe/solutions/vision/pose_landmarker#models"
            )
        self.model_path = str(model_path)
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence

    def process_video(
        self,
        video_path: str,
        video_id: str,
        on_progress: Optional[Callable] = None,
        skip_frames: int = 0,
    ) -> TrackingResult:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration_ms = (frame_count / fps) * 1000 if fps > 0 else 0

        result = TrackingResult(
            video_id=video_id,
            fps=fps,
            frame_count=frame_count,
            duration_ms=duration_ms,
            width=width,
            height=height,
        )

        BaseOptions = mp.tasks.BaseOptions
        PoseLandmarker = mp.tasks.vision.PoseLandmarker
        PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=self.model_path),
            running_mode=VisionRunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=self.min_detection_confidence,
            min_pose_presence_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        )

        with PoseLandmarker.create_from_options(options) as landmarker:
            frame_idx = 0
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                if skip_frames > 0 and frame_idx % (skip_frames + 1) != 0:
                    frame_idx += 1
                    continue

                timestamp_ms = (frame_idx / fps) * 1000 if fps > 0 else 0

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                detection = landmarker.detect_for_video(mp_image, int(timestamp_ms))

                frame_landmarks = []
                if detection.pose_landmarks and len(detection.pose_landmarks) > 0:
                    for i, lm in enumerate(detection.pose_landmarks[0]):
                        frame_landmarks.append({
                            "id": i,
                            "x": round(lm.x, 5),
                            "y": round(lm.y, 5),
                            "z": round(lm.z, 5),
                            "visibility": round(lm.visibility, 3),
                        })

                result.frames.append(FrameLandmarks(
                    frame_idx=frame_idx,
                    timestamp_ms=round(timestamp_ms, 1),
                    landmarks=frame_landmarks,
                ))

                if on_progress and frame_idx % 5 == 0:
                    on_progress(frame_idx, frame_count, frame_landmarks, timestamp_ms)

                frame_idx += 1

        cap.release()
        return result

    @staticmethod
    def extract_tracking_curve(
        result: TrackingResult,
        landmark_ids: list[int],
        axis: str = "y",
    ) -> list[dict]:
        """Extract position values for given landmarks over time.
        Returns list of {at: ms, value: 0.0-1.0} for the specified axis.
        For multiple landmarks, averages their positions."""
        curve = []
        for frame_data in result.frames:
            if not frame_data.landmarks:
                continue

            values = []
            for lm_id in landmark_ids:
                if lm_id < len(frame_data.landmarks):
                    lm = frame_data.landmarks[lm_id]
                    if lm["visibility"] > 0.3:
                        values.append(lm[axis])

            if values:
                avg_value = sum(values) / len(values)
                curve.append({
                    "at": frame_data.timestamp_ms,
                    "value": avg_value,
                })
        return curve
