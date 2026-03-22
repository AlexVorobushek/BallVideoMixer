# main.py
import os
from glob import glob
from typing import List

import cv2

from config import (
    ColorThresholdConfig,
    BallDetectionConfig,
    MotionConfig,
    TransitionConfig,
    AppConfig,
)
from detector import BallDetector
from tracker import BallTracker
from io_utils import read_frame_sequences, get_video_writer, get_video_meta
from visualization import draw_ball
from transition import find_best_glue_point
from stitch_utils import lerp_ball_state, warp_frame


def stitch_two_videos(
    frames1,
    frames2,
    cfg,
    out_path,
    fps,
    frame_size
):
    detector = BallDetector()
    tracker = BallTracker(detector, cfg.motion)

    track1 = tracker.track(frames1)
    track2 = tracker.track(frames2)

    n = cfg.transition.search_n
    m = cfg.transition.ramp_m
    k = cfg.transition.crossfade_k

    w, h = frame_size
    glue = find_best_glue_point(track1, track2, n, cfg.transition.max_scale, w, h, m, k)

    # есть s1, s2
    # требуется создать новый target_track размером 2m, начало которого - s1, конец - s2.

    # каждый кадр из первого видео, начиная с frame_idx1, заканчивая кадром frame_idx1 + m + k, 
    # строгим образом подноняем зум и смещение, чтобы круг с первого видео совпал с соответствующим состоянием из target_track.
    # не обращаем внимание на то, выходит ли обзор за границы экрана

    # каждый кадр из второго видео, начиная с frame_idx2 - m - k, заканчивая кадром frame_idx2, 
    # строгим образом подноняем зум и смещение, чтобы круг со второго видео совпал с соответствующим состоянием из target_track.
    # не обращаем внимание на то, выходит ли обзор за границы экрана

    # записываем полученные кадры с первого видео, начиная с frame_idx1, заканчивая на frame_idx1 + m - k

    # записываем полученные кадры с первого и второго видео (плавный переход), начиная с frame_idx1 + m - k, заканчивая frame_idx1 + m + k

    # записываем полученные кадры со второго видео, начиная с frame_idx1 + m + k, заканчивая на frame_idx1 + 2m (то же самое, что и frame_idx2)

    # записываем оставшиеся кадры из второго видео

    writer = get_video_writer(out_path, fps, frame_size)
    prev_state = None

    # 1. видео1 до перехода
    start1 = max(0, glue.frame_idx1 - m)
    for i in range(start1):
        f = cv2.resize(frames1[i], frame_size)
        drawn = draw_ball(f, track1[i].state, prev_state)
        writer.write(f)
        if track1[i].state is not None:
            prev_state = track1[i].state

    # 2. переход
    s1 = track1[glue.frame_idx1].state
    s2 = track2[glue.frame_idx2].state

    total = 2 * m

    target_track = [
        lerp_ball_state(s1, s2, i / (total - 1)) for i in range(total)
    ]

    # ---- ФАЗА 1: только видео1 ----
    for i in range(0, m - k):
        idx1 = glue.frame_idx1 + i

        f1 = cv2.resize(frames1[idx1], frame_size)
        src = track1[idx1].state or s1
        tgt = target_track[i]

        frame = warp_frame(f1, src, tgt, frame_size)

        drawn = draw_ball(frame, tgt, prev_state)
        writer.write(drawn)
        prev_state = tgt

    # ---- ФАЗА 2: crossfade ----
    for i in range(m - k, m + k):
        idx1 = glue.frame_idx1 + i
        idx2 = glue.frame_idx2 - m + i

        f1 = cv2.resize(frames1[idx1], frame_size)
        f2 = cv2.resize(frames2[idx2], frame_size)

        tgt = target_track[i]

        src1 = track1[idx1].state or s1
        src2 = track2[idx2].state or s2

        v1 = warp_frame(f1, src1, tgt, frame_size)
        v2 = warp_frame(f2, src2, tgt, frame_size)

        alpha = (i - (m - k)) / (2 * k)
        blended = cv2.addWeighted(v1, 1 - alpha, v2, alpha, 0)

        drawn = draw_ball(blended, tgt, prev_state)
        writer.write(drawn)
        prev_state = tgt

    # ---- ФАЗА 3: только видео2 ----
    for i in range(m + k, total):
        idx2 = glue.frame_idx2 - m + i

        f2 = cv2.resize(frames2[idx2], frame_size)
        src = track2[idx2].state or s2
        tgt = target_track[i]

        frame = warp_frame(f2, src, tgt, frame_size)

        drawn = draw_ball(frame, tgt, prev_state)
        writer.write(drawn)
        prev_state = tgt

    # 3. остаток видео2
    start2 = glue.frame_idx2 + 1
    for j in range(max(start2, glue.frame_idx2 + 1), len(frames2)):
        f2 = cv2.resize(frames2[j], frame_size)
        drawn = draw_ball(f2, track2[j].state, prev_state)
        writer.write(f2)
        if track2[j].state is not None:
            prev_state = track2[j].state

    writer.release()
    print(f"Склейка завершена (n={n}, m={m}, k={k})")

def main():
    black_cfg = ColorThresholdConfig(lower=(0, 0, 0), upper=(180, 255, 80))
    motion_cfg = MotionConfig(velocity_delta_frames=1)
    transition_cfg = TransitionConfig(search_n=20, ramp_m=6, crossfade_k=6, max_scale=2.5)
    app_cfg = AppConfig(motion=motion_cfg, transition=transition_cfg)

    video_files = sorted(glob(os.path.join("frames", "*.mp4")))
    if len(video_files) < 2:
        raise RuntimeError("Нужно минимум два видео")

    fps, frame_size = get_video_meta(video_files[0])
    videos = read_frame_sequences()
    frames1 = videos[0]
    frames2 = videos[1]

    stitch_two_videos(frames1, frames2, app_cfg,
                      out_path=os.path.join("output", "output_stitched.mp4"),
                      fps=fps, frame_size=frame_size)


if __name__ == "__main__":
    main()