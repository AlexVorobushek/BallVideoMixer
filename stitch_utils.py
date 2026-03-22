import cv2
import numpy as np
from typing import Tuple

from ball_state import BallState


def lerp(a: float, b: float, t: float) -> float:
    return a + t * (b - a)


def lerp_ball_state(s1: BallState, s2: BallState, t: float) -> BallState:
    return BallState(
        x=lerp(s1.x, s2.x, t),
        y=lerp(s1.y, s2.y, t),
        r=lerp(s1.r, s2.r, t),
        vx=lerp(s1.vx, s2.vx, t),
        vy=lerp(s1.vy, s2.vy, t),
        vr=lerp(s1.vr, s2.vr, t)
    )


def warp_frame(
    frame: np.ndarray,
    source_state: BallState,
    target_state: BallState,
    output_size: Tuple[int, int]
) -> np.ndarray:
    """
    ЖЁСТКОЕ аффинное преобразование:
    source_circle → target_circle

    Без приближений, без накопления ошибки.
    """

    out_w, out_h = output_size

    if source_state is None or source_state.r < 0.1:
        return cv2.resize(frame, output_size)

    # scale (радиус → радиус)
    s = target_state.r / source_state.r

    # точное решение:
    # target = s * source + t
    tx = target_state.x - s * source_state.x
    ty = target_state.y - s * source_state.y

    M = np.array([
        [s, 0, tx],
        [0, s, ty]
    ], dtype=np.float32)

    warped = cv2.warpAffine(
        frame,
        M,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,   # ← ЧЕРНЫЕ ОБЛАСТИ БУДУТ
        borderValue=(0, 0, 0)
    )

    return warped