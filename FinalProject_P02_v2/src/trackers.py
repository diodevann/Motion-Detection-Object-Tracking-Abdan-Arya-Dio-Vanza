from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .detectors import Detection


@dataclass
class Track:
    track_id: int
    bbox: Tuple[float, float, float, float]  # x, y, w, h
    centroid: Tuple[float, float]
    last_centroid: Tuple[float, float]
    velocity: Tuple[float, float] = (0.0, 0.0)
    speed: float = 0.0
    disappeared: int = 0
    observed: bool = True
    points: Optional[np.ndarray] = None
    age: int = 1
    hits: int = 1


def _bbox_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _center(bbox: Tuple[float, float, float, float]) -> Tuple[float, float]:
    x, y, w, h = bbox
    return x + w / 2.0, y + h / 2.0


def _greedy_match(cost: np.ndarray, max_cost: float) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """Dependency-free global greedy assignment for track/detection pairs."""
    if cost.size == 0:
        return [], list(range(cost.shape[0])), list(range(cost.shape[1]))
    candidates = [(float(cost[i, j]), i, j) for i in range(cost.shape[0]) for j in range(cost.shape[1])]
    candidates.sort(key=lambda item: item[0])
    used_rows, used_cols, matches = set(), set(), []
    for value, i, j in candidates:
        if value > max_cost:
            break
        if i not in used_rows and j not in used_cols:
            used_rows.add(i)
            used_cols.add(j)
            matches.append((i, j))
    return matches, [i for i in range(cost.shape[0]) if i not in used_rows], [j for j in range(cost.shape[1]) if j not in used_cols]


class CentroidTracker:
    """Multi-object tracker using centroid distance and bounding-box overlap."""

    def __init__(self, max_disappeared: int = 12, max_distance: float = 150.0) -> None:
        self.next_id = 1
        self.tracks: Dict[int, Track] = {}
        self.max_disappeared = int(max_disappeared)
        self.max_distance = float(max_distance)

    def _register(self, detection: Detection) -> None:
        x, y, w, h = detection.bbox
        c = detection.centroid
        self.tracks[self.next_id] = Track(self.next_id, (float(x), float(y), float(w), float(h)), c, c)
        self.next_id += 1

    def update(self, detections: List[Detection], dt: float) -> List[Track]:
        dt = max(float(dt), 1e-6)
        track_ids = list(self.tracks.keys())

        if not track_ids:
            for detection in detections:
                self._register(detection)
            return list(self.tracks.values())

        if not detections:
            for track in self.tracks.values():
                track.disappeared += 1
                track.observed = False
                track.age += 1
            self._remove_stale()
            return list(self.tracks.values())

        frame_diag = 1.0
        centers_t = np.array([self.tracks[tid].centroid for tid in track_ids], dtype=np.float32)
        centers_d = np.array([det.centroid for det in detections], dtype=np.float32)
        distances = np.linalg.norm(centers_t[:, None, :] - centers_d[None, :, :], axis=2)
        cost = np.full(distances.shape, 1e6, dtype=np.float32)
        for i, tid in enumerate(track_ids):
            track = self.tracks[tid]
            predicted_center = np.array(track.centroid) + np.array(track.velocity) * dt
            for j, det in enumerate(detections):
                predicted_distance = float(np.linalg.norm(predicted_center - np.array(det.centroid)))
                overlap = _bbox_iou(track.bbox, tuple(map(float, det.bbox)))
                gate = self.max_distance * (1.0 + min(track.disappeared, 5) * 0.25)
                if predicted_distance <= gate or overlap >= 0.05:
                    cost[i, j] = (predicted_distance / max(gate, 1.0)) * 0.75 + (1.0 - overlap) * 0.25

        matches, unmatched_tracks, unmatched_dets = _greedy_match(cost, max_cost=1.0)
        for i, j in matches:
            track = self.tracks[track_ids[i]]
            det = detections[j]
            old = track.centroid
            new = det.centroid
            track.velocity = ((new[0] - old[0]) / dt, (new[1] - old[1]) / dt)
            track.speed = float(np.hypot(*track.velocity))
            x, y, w, h = det.bbox
            track.bbox = (float(x), float(y), float(w), float(h))
            track.last_centroid = old
            track.centroid = new
            track.disappeared = 0
            track.observed = True
            track.age += 1
            track.hits += 1

        for i in unmatched_tracks:
            track = self.tracks[track_ids[i]]
            track.disappeared += 1
            track.observed = False
            track.age += 1

        for j in unmatched_dets:
            self._register(detections[j])

        self._remove_stale()
        return list(self.tracks.values())

    def _remove_stale(self) -> None:
        stale = [tid for tid, track in self.tracks.items() if track.disappeared > self.max_disappeared]
        for tid in stale:
            del self.tracks[tid]


class LucasKanadeTracker(CentroidTracker):
    """Detection-assisted Lucas-Kanade tracker.

    Sparse features estimate object displacement between frames. Current motion
    detections correct box drift and initialize new tracks. This is intentionally
    a classical CV baseline, not a learned person re-identification system.
    """

    def __init__(
        self,
        max_disappeared: int = 12,
        max_distance: float = 180.0,
        max_features: int = 60,
        min_features: int = 5,
    ) -> None:
        super().__init__(max_disappeared, max_distance)
        self.prev_gray: Optional[np.ndarray] = None
        self.max_features = int(max_features)
        self.min_features = int(min_features)

    def _features_in_box(self, gray: np.ndarray, bbox: Tuple[float, float, float, float]) -> Optional[np.ndarray]:
        x, y, w, h = [int(round(v)) for v in bbox]
        frame_h, frame_w = gray.shape[:2]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(frame_w, x + max(1, w)), min(frame_h, y + max(1, h))
        if x2 <= x1 or y2 <= y1:
            return None
        roi = gray[y1:y2, x1:x2]
        mask = np.zeros_like(roi)
        mask[:] = 255
        points = cv2.goodFeaturesToTrack(
            roi,
            maxCorners=self.max_features,
            qualityLevel=0.01,
            minDistance=5,
            blockSize=7,
            mask=mask,
        )
        if points is None:
            return None
        points[:, 0, 0] += x1
        points[:, 0, 1] += y1
        return points.astype(np.float32)

    def update_with_frame(self, frame: np.ndarray, detections: List[Detection], dt: float) -> List[Track]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        dt = max(float(dt), 1e-6)

        # Predict existing boxes using sparse optical flow.
        if self.prev_gray is not None:
            for track in list(self.tracks.values()):
                if track.points is None or len(track.points) < self.min_features:
                    track.points = self._features_in_box(self.prev_gray, track.bbox)
                if track.points is None or len(track.points) == 0:
                    continue
                next_points, status, _ = cv2.calcOpticalFlowPyrLK(
                    self.prev_gray,
                    gray,
                    track.points,
                    None,
                    winSize=(21, 21),
                    maxLevel=3,
                    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
                )
                if next_points is None or status is None:
                    track.points = None
                    continue
                good_old = track.points[status.reshape(-1) == 1]
                good_new = next_points[status.reshape(-1) == 1]
                if len(good_new) >= self.min_features:
                    displacement = np.median(good_new - good_old, axis=0).reshape(-1)
                    dx, dy = float(displacement[0]), float(displacement[1])
                    x, y, w, h = track.bbox
                    old_center = track.centroid
                    track.bbox = (x + dx, y + dy, w, h)
                    track.centroid = _center(track.bbox)
                    track.velocity = ((track.centroid[0] - old_center[0]) / dt, (track.centroid[1] - old_center[1]) / dt)
                    track.speed = float(np.hypot(*track.velocity))
                    track.points = good_new.reshape(-1, 1, 2).astype(np.float32)
                    track.observed = False
                else:
                    track.points = good_new.reshape(-1, 1, 2).astype(np.float32) if len(good_new) else None

        # Associate current detector boxes to predicted tracks.
        track_ids = list(self.tracks.keys())
        if not track_ids:
            for det in detections:
                self._register(det)
        elif detections:
            cost = np.full((len(track_ids), len(detections)), 1e6, dtype=np.float32)
            for i, tid in enumerate(track_ids):
                track = self.tracks[tid]
                pred_center = _center(track.bbox)
                for j, det in enumerate(detections):
                    dist = float(np.linalg.norm(np.array(pred_center) - np.array(det.centroid)))
                    overlap = _bbox_iou(track.bbox, tuple(map(float, det.bbox)))
                    gate = self.max_distance * (1.0 + min(track.disappeared, 5) * 0.3)
                    if dist <= gate or overlap >= 0.05:
                        cost[i, j] = 0.7 * dist / max(gate, 1.0) + 0.3 * (1.0 - overlap)
            matches, unmatched_tracks, unmatched_dets = _greedy_match(cost, max_cost=1.0)
            for i, j in matches:
                track = self.tracks[track_ids[i]]
                det = detections[j]
                old = track.centroid
                new = det.centroid
                track.velocity = ((new[0] - old[0]) / dt, (new[1] - old[1]) / dt)
                track.speed = float(np.hypot(*track.velocity))
                x, y, w, h = det.bbox
                track.bbox = (float(x), float(y), float(w), float(h))
                track.last_centroid = old
                track.centroid = new
                track.disappeared = 0
                track.observed = True
                track.age += 1
                track.hits += 1
                track.points = self._features_in_box(gray, track.bbox)
            for i in unmatched_tracks:
                track = self.tracks[track_ids[i]]
                track.disappeared += 1
                track.observed = False
                track.age += 1
                track.centroid = _center(track.bbox)
                if track.disappeared > self.max_disappeared:
                    track.points = None
            for j in unmatched_dets:
                self._register(detections[j])
        else:
            for track in self.tracks.values():
                track.disappeared += 1
                track.observed = False
                track.age += 1
                track.centroid = _center(track.bbox)

        self._remove_stale()
        # Replenish features in current frame after flow-only updates.
        for track in self.tracks.values():
            x, y, w, h = track.bbox
            frame_h, frame_w = gray.shape[:2]
            x = float(np.clip(x, 0, max(0, frame_w - 1)))
            y = float(np.clip(y, 0, max(0, frame_h - 1)))
            w = float(np.clip(w, 1, frame_w - x))
            h = float(np.clip(h, 1, frame_h - y))
            track.bbox = (x, y, w, h)
            track.centroid = _center(track.bbox)
            if track.points is None or len(track.points) < self.min_features:
                track.points = self._features_in_box(gray, track.bbox)
        self.prev_gray = gray
        return list(self.tracks.values())
