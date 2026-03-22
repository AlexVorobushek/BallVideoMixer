import os
from glob import glob
from typing import List, Tuple
import cv2
import numpy as np


def ensure_output_dir():
    os.makedirs("output", exist_ok=True)


def read_frame_sequences() -> List[List[np.ndarray]]:
    """
    Читает видео из папки frames:
    frame-1.mp4, frame-2.mp4, ...
    """
    base = "frames"
    if not os.path.isdir(base):
        raise RuntimeError("Папка 'frames' не найдена")

    video_files = sorted(glob(os.path.join(base, "*.mp4")))
    if not video_files:
        raise RuntimeError("В папке 'frames' нет .mp4 файлов")

    videos: List[List[np.ndarray]] = []

    for path in video_files:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            continue

        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)

        cap.release()

        if frames:
            videos.append(frames)

    return videos


def get_video_meta(path: str):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Не удалось открыть видео: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    cap.release()
    return fps, (width, height)


def get_video_writer(path: str, fps: float, frame_size: Tuple[int, int]):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(path, fourcc, fps, frame_size)