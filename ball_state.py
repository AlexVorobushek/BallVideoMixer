from dataclasses import dataclass
from typing import Tuple

@dataclass
class BallState:
    """
    Вектор состояния мяча:
    [x, y, r, vx, vy, vr]
    x, y  - положение центра
    r     - радиус
    vx,vy - скорость центра (первые производные)
    vr    - производная радиуса
    """
    x: float
    y: float
    r: float
    vx: float
    vy: float
    vr: float

    def as_vector(self):
        return (self.x, self.y, self.r, self.vx, self.vy, self.vr)

    @classmethod
    def from_positions(
        cls,
        pos_now: Tuple[float, float],
        radius_now: float,
        pos_prev: Tuple[float, float] | None,
        radius_prev: float | None,
        delta_frames: int
    ) -> "BallState":
        if pos_prev is None or radius_prev is None or delta_frames <= 0:
            return cls(
                x=pos_now[0],
                y=pos_now[1],
                r=radius_now,
                vx=0.0,
                vy=0.0,
                vr=0.0
            )
        vx = (pos_now[0] - pos_prev[0]) / delta_frames
        vy = (pos_now[1] - pos_prev[1]) / delta_frames
        vr = (radius_now - radius_prev) / delta_frames
        return cls(
            x=pos_now[0],
            y=pos_now[1],
            r=radius_now,
            vx=vx,
            vy=vy,
            vr=vr
        )