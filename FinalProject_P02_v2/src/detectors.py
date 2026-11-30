from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np


@dataclass
class Detection:
    bbox: Tuple[int, int, int, int]  # x, y, width, height
    centroid: Tuple[float, float]
    area: float


class FrameDifferencingDetector:
    """Detect moving foreground by differencing consecutive processed frames."""

    def __init__(
        self,
        threshold: int = 22,
        blur_kernel: int = 5,
        min_area: float = 900.0,
        morphology_kernel: int = 5,
        use_clahe: bool = False,
    ) -> None:
        self.threshold = int(threshold)
        self.min_area = float(min_area)
        self.blur_kernel = max(1, int(blur_kernel) | 1)
        self.kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (max(1, morphology_kernel), max(1, morphology_kernel)),
        )
        self.previous_gray: np.ndarray | None = None
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)) if use_clahe else None

    def apply(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.clahe is not None:
            gray = self.clahe.apply(gray)
        gray = cv2.GaussianBlur(gray, (self.blur_kernel, self.blur_kernel), 0)

        if self.previous_gray is None:
            self.previous_gray = gray
            return np.zeros_like(gray)

        difference = cv2.absdiff(self.previous_gray, gray)
        self.previous_gray = gray
        _, mask = cv2.threshold(difference, self.threshold, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel, iterations=2)
        return mask


class MOG2Detector:
    """Foreground segmentation using OpenCV MOG2 background subtraction."""

    def __init__(
        self,
        history: int = 300,
        var_threshold: float = 32.0,
        min_area: float = 900.0,
        morphology_kernel: int = 5,
        detect_shadows: bool = True,
        learning_rate: float = -1.0,
    ) -> None:
        self.min_area = float(min_area)
        self.learning_rate = float(learning_rate)
        self.subtractor = cv2.createBackgroundSubtractorMOG2(
            history=int(history),
            varThreshold=float(var_threshold),
            detectShadows=bool(detect_shadows),
        )
        self.kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (max(1, morphology_kernel), max(1, morphology_kernel)),
        )

    def apply(self, frame: np.ndarray, warmup: bool = False) -> np.ndarray:
        mask = self.subtractor.apply(frame, learningRate=self.learning_rate)
        # MOG2 with shadow detection labels shadows as 127. Keep only definite foreground.
        _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel, iterations=2)
        if warmup:
            return np.zeros_like(mask)
        return mask


def extract_detections(
    mask: np.ndarray,
    min_area: float = 1600.0,
    max_area_ratio: float = 0.55,
    min_height_ratio: float = 0.10,
    max_aspect_ratio: float = 1.8,
) -> List[Detection]:
    """Convert foreground contours into candidate object boxes.

    This is motion segmentation, not semantic person recognition. Any sufficiently
    large moving foreground object can become a detection.
    """
    frame_h, frame_w = mask.shape[:2]
    frame_area = float(frame_h * frame_w)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detections: List[Detection] = []

    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area or area > frame_area * max_area_ratio:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if h < frame_h * min_height_ratio:
            continue
        aspect = w / max(float(h), 1.0)
        if aspect > max_aspect_ratio:
            continue
        moments = cv2.moments(contour)
        if moments["m00"] > 0:
            cx = moments["m10"] / moments["m00"]
            cy = moments["m01"] / moments["m00"]
        else:
            cx, cy = x + w / 2.0, y + h / 2.0
        detections.append(Detection((x, y, w, h), (float(cx), float(cy)), area))

    detections.sort(key=lambda d: d.area, reverse=True)
    return detections
