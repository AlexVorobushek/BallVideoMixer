from dataclasses import dataclass
from typing import List, Tuple

from ball_state import BallState
from tracker import TrackPoint


@dataclass
class GlueParams:
    frame_idx1: int
    frame_idx2: int
    target_pos: Tuple[float, float]
    cost: float
    r_out: float


def find_best_glue_point(
    track1: List[TrackPoint],
    track2: List[TrackPoint],
    search_n: int,
    max_scale: float,
    frame_w: int,
    frame_h: int,
    m: int,
    k: int
) -> GlueParams:

    n1 = min(search_n, len(track1))
    n2 = min(search_n, len(track2))

    # ВАЖНО: корректные диапазоны
    tail_start = len(track1) - n1
    tail_end = len(track1) - (m + k)
    head_start = m + k
    head_end = n2

    tail1 = [
        (i, track1[i].state)
        for i in range(tail_start, max(tail_start, tail_end))
        if track1[i].state is not None
    ]

    head2 = [
        (i, track2[i].state)
        for i in range(head_start, head_end)
        if track2[i].state is not None
    ]

    if not tail1 or not head2:
        return GlueParams(-1, -1, (frame_w/2, frame_h/2), 999999.0, 0.0)

    best_cost = float('inf')
    best = None
    out_cx, out_cy = frame_w / 2.0, frame_h / 2.0

    for idx1, s1 in tail1:
        for idx2, s2 in head2:
            if s2.r < 0.1:
                continue

            r_target = max(s1.r, s2.r)
            scale = min(max_scale, max(1.0, r_target / min(s1.r, s2.r)))
            scale1 = scale if s1.r < s2.r else 1.0
            scale2 = scale if s2.r < s1.r else 1.0

            vel_cost = (abs(scale1*s1.vx - scale2*s2.vx) +
                        abs(scale1*s1.vy - scale2*s2.vy) +
                        3*abs(scale1*s1.vr - scale2*s2.vr))

            size_cost = abs(s1.r*scale1 - s2.r*scale2)

            total_cost = vel_cost + 100*size_cost

            if total_cost < best_cost:
                best_cost = total_cost
                best = GlueParams(
                    frame_idx1=idx1,
                    frame_idx2=idx2,
                    target_pos=((s1.x + s2.x) / 2, (s1.y + s2.y) / 2),
                    cost=total_cost,
                    r_out=r_target
                )

    print(f"Лучшая пара: video1[{best.frame_idx1}] + video2[{best.frame_idx2}]")
    return best