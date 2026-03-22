from typing import NamedTuple, Tuple, Optional
import cv2
import numpy as np
import os

class BallDetectionResult(NamedTuple):
    center: Tuple[int, int]
    radius: float
    found: bool

class BallDetector:
    def __init__(self):
        # ----------------- параметры -----------------
        self.min_radius = 10         # минимальный радиус мяча в пикселях
        self.max_radius = 800         # максимальный радиус мяча в пикселях
        self.dp = 1                # разрешение аккумулятора для Hough
        self.param1 = 40             # порог Canny
        self.param2 = 15             # порог обнаружения центров
        self.scale = 0.5             # downscale для ускорения
        self.equalize = True         # применять equalizeHist
        self.threshold_value = 60    # порог для THRESH_BINARY_INV
        # --------------------------------------------
        self.debug_idx = 0

    def detect(self, frame: np.ndarray,
               prev_center: Optional[Tuple[int,int]] = None,
               prev_radius: Optional[int] = None) -> BallDetectionResult:
        h, w = frame.shape[:2]
        orig = frame.copy()

        # ----------------- gray + blur -----------------
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5,5), 0)

        # ----------------- equalize + threshold -----------------
        if self.equalize:
            gray_eq = gray
            # gray_eq = cv2.equalizeHist(gray)
        else:
            gray_eq = gray
        _, gray_thresh = cv2.threshold(gray_eq, self.threshold_value, 255, cv2.THRESH_BINARY_INV)

        # ----------------- downscale -----------------
        small = cv2.resize(gray_thresh, (int(w*self.scale), int(h*self.scale)))
        min_r = max(2, int(self.min_radius*self.scale))
        max_r = max(5, int(self.max_radius*self.scale))

        # ----------------- ROI -----------------
        if prev_center is not None and prev_radius is not None:
            cx, cy = int(prev_center[0]*self.scale), int(prev_center[1]*self.scale)
            r = int(prev_radius*self.scale*2)
            x1 = max(cx - r, 0)
            y1 = max(cy - r, 0)
            x2 = min(cx + r, small.shape[1])
            y2 = min(cy + r, small.shape[0])
            roi = small[y1:y2, x1:x2]
            offset = (x1, y1)
            self._save_debug(roi, "roi")
        else:
            roi = small
            offset = (0,0)

        # ----------------- HoughCircles -----------------
        circles = cv2.HoughCircles(
            roi,
            cv2.HOUGH_GRADIENT,
            dp=self.dp,
            minDist=self.min_radius*self.scale,
            param1=self.param1,
            param2=self.param2,
            minRadius=min_r,
            maxRadius=max_r
        )

        if circles is not None and len(circles) > 0:
            c = circles[0][0]
            x = int((c[0] + offset[0]) / self.scale)
            y = int((c[1] + offset[1]) / self.scale)
            r = int(c[2] / self.scale)

            debug_overlay = orig.copy()
            cv2.circle(debug_overlay, (x,y), r, (0,0,255), 2)
            cv2.circle(debug_overlay, (x,y), 2, (0,255,0), -1)
        else:
            # fallback: центр кадра + минимальный радиус
            x, y, r = w//2, h//2, self.min_radius
            debug_overlay = orig.copy()
            cv2.circle(debug_overlay, (x,y), r, (0,0,255), 2)

        self.debug_idx += 1
        return BallDetectionResult((x,y), r, True)