# config.py
from dataclasses import dataclass
from typing import Tuple
import numpy as np


@dataclass
class ColorThresholdConfig:
    lower: Tuple[int, int, int]
    upper: Tuple[int, int, int]


@dataclass
class BallDetectionConfig:
    min_radius: int
    max_radius: int
    radius_step: int
    angle_steps: int
    outer_scale: float
    frame: np.ndarray


@dataclass
class MotionConfig:
    velocity_delta_frames: int


@dataclass
class TransitionConfig:
    search_n: int = 7          # n — поиск лучшей пары
    ramp_m: int = 7            # m — рампа масштаба/смещения/исходных кадров
    crossfade_k: int = 7       # k — цветовой переход (alpha)
    max_scale: float = 2.5


@dataclass
class AppConfig:
    motion: MotionConfig
    transition: TransitionConfig