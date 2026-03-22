# tracker.py
from typing import List, Optional, NamedTuple, Tuple
import numpy as np
from tqdm import tqdm

from detector import BallDetector, BallDetectionResult
from config import MotionConfig
from ball_state import BallState


class TrackPoint(NamedTuple):
    frame_index: int
    state: Optional[BallState]  # None, если мяч не найден


class BallTracker:
    def __init__(self, detector: BallDetector, motion_config: MotionConfig):
        self.detector = detector
        self.motion_config = motion_config

    def track(self, frames: List[np.ndarray]) -> List[TrackPoint]:
        detections: List[BallDetectionResult] = []

        # --- 1. Детекция ---
        for frame in tqdm(frames, desc="Detecting ball", leave=False):
            detections.append(self.detector.detect(frame))

        track: List[TrackPoint] = []
        delta = self.motion_config.velocity_delta_frames

        # --- 2. Построение трека ---
        for i, det in tqdm(enumerate(detections), total=len(detections), desc="Tracking", leave=False):
            if not det.found:
                track.append(TrackPoint(i, None))
                continue

            pos_now = (float(det.center[0]), float(det.center[1]))
            radius_now = float(det.radius)

            pos_prev: Optional[Tuple[float, float]] = None
            radius_prev: Optional[float] = None

            if i - delta >= 0 and detections[i - delta].found:
                d_prev = detections[i - delta]
                pos_prev = (float(d_prev.center[0]), float(d_prev.center[1]))
                radius_prev = float(d_prev.radius)

            state = BallState.from_positions(
                pos_now=pos_now,
                radius_now=radius_now,
                pos_prev=pos_prev,
                radius_prev=radius_prev,
                delta_frames=delta if pos_prev is not None else 0
            )

            track.append(TrackPoint(i, state))

        return track