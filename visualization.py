from typing import Optional, Tuple
import cv2
import numpy as np

from ball_state import BallState

GREEN = (0, 255, 0)

def draw_ball(
    frame: np.ndarray,
    state: Optional[BallState],
    prev_state: Optional[BallState]
) -> np.ndarray:
    """
    Рисует:
    - зелёный круг по центру и радиусу мяча
    - зелёную линию смещения центра между кадрами (скорость)
    """
    img = frame.copy()

    if state is None:
        return img

    center = (int(state.x), int(state.y))
    radius = max(1, int(state.r))

    # круг
    cv2.circle(img, center, radius, GREEN, 2)  # [web:1][web:4]

    # линия скорости (из предыдущего центра в текущий)
    if prev_state is not None:
        prev_center = (int(prev_state.x), int(prev_state.y))
        cv2.line(img, prev_center, center, GREEN, 2)  # [web:1][web:4]

    return img