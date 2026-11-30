from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def iou_xyxy(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    x1, y1 = max(ax1, bx1), max(ay1, by1)
    x2, y2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _greedy_iou_match(preds: List[dict], gts: List[dict], threshold: float):
    pairs = []
    for pi, pred in enumerate(preds):
        pb = (pred["xmin"], pred["ymin"], pred["xmax"], pred["ymax"])
        for gi, gt in enumerate(gts):
            gb = (gt["xmin"], gt["ymin"], gt["xmax"], gt["ymax"])
            value = iou_xyxy(pb, gb)
            if value >= threshold:
                pairs.append((value, pi, gi))
    pairs.sort(reverse=True)
    used_p, used_g, matches = set(), set(), []
    for value, pi, gi in pairs:
        if pi not in used_p and gi not in used_g:
            used_p.add(pi)
            used_g.add(gi)
            matches.append((pi, gi, value))
    return matches


def evaluate_run(run_dir: Path, annotation_csv: Path, iou_threshold: float = 0.5) -> dict:
    """Evaluate detections and ID continuity at annotated processed-frame indices.

    Ground-truth CSV columns: frame, object_id, xmin, ymin, xmax, ymax.
    Frame indices are the processed-frame indices shown in tracking.csv.
    """
    det_path = run_dir / "detections.csv"
    track_path = run_dir / "tracking.csv"
    if not det_path.exists() or not track_path.exists():
        raise FileNotFoundError(f"Run folder must contain detections.csv and tracking.csv: {run_dir}")
    gt_df = pd.read_csv(annotation_csv)
    required = {"frame", "object_id", "xmin", "ymin", "xmax", "ymax"}
    missing = required.difference(gt_df.columns)
    if missing:
        raise ValueError(f"Ground-truth CSV is missing columns: {sorted(missing)}")
    det_df = pd.read_csv(det_path)
    trk_df = pd.read_csv(track_path)
    if det_df.empty and gt_df.empty:
        raise ValueError("Ground-truth and detection files are both empty.")

    total_tp = total_fp = total_fn = 0
    matched_ious, position_errors = [], []
    last_track_for_gt: Dict[str, int] = {}
    id_switches = 0
    # Only score frames that were annotated. Predictions in unannotated frames
    # must not be counted as false positives because no reference box exists there.
    frames = sorted(gt_df["frame"].astype(int).unique())

    for frame in frames:
        raw_gt_rows = gt_df[gt_df["frame"].astype(int) == int(frame)].to_dict("records")
        # object_id=0 and a zero-area box is the explicit "no person in frame" marker.
        gt_rows = [
            row for row in raw_gt_rows
            if str(row["object_id"]) not in {"0", "0.0", "nan", "None"}
            and float(row["xmax"]) > float(row["xmin"])
            and float(row["ymax"]) > float(row["ymin"])
        ]
        pred_rows = det_df[det_df["frame"].astype(int) == int(frame)].to_dict("records")
        matches = _greedy_iou_match(pred_rows, gt_rows, iou_threshold)
        tp = len(matches)
        total_tp += tp
        total_fp += len(pred_rows) - tp
        total_fn += len(gt_rows) - tp

        for pi, gi, overlap in matches:
            pred, gt = pred_rows[pi], gt_rows[gi]
            matched_ious.append(overlap)
            pcx = (float(pred["xmin"]) + float(pred["xmax"])) / 2.0
            pcy = (float(pred["ymin"]) + float(pred["ymax"])) / 2.0
            gcx = (float(gt["xmin"]) + float(gt["xmax"])) / 2.0
            gcy = (float(gt["ymin"]) + float(gt["ymax"])) / 2.0
            position_errors.append(float(np.hypot(pcx - gcx, pcy - gcy)))
            gt_id = str(gt["object_id"])
            pred_id = int(pred["track_id"])
            if gt_id in last_track_for_gt and last_track_for_gt[gt_id] != pred_id:
                id_switches += 1
            last_track_for_gt[gt_id] = pred_id

    precision = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0
    recall = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    # Tracking continuity on the same sampled frames, including flow-only predictions.
    gt_frames = sorted(gt_df["frame"].astype(int).unique())
    tracked_matches = 0
    for frame in gt_frames:
        raw_gt_rows = gt_df[gt_df["frame"].astype(int) == int(frame)].to_dict("records")
        gt_rows = [
            row for row in raw_gt_rows
            if str(row["object_id"]) not in {"0", "0.0", "nan", "None"}
            and float(row["xmax"]) > float(row["xmin"])
            and float(row["ymax"]) > float(row["ymin"])
        ]
        rows = trk_df[trk_df["frame"].astype(int) == int(frame)].to_dict("records")
        matches = _greedy_iou_match(rows, gt_rows, iou_threshold)
        tracked_matches += len(matches)

    return {
        "run": run_dir.name,
        "annotation_file": annotation_csv.name,
        "iou_threshold": iou_threshold,
        "TP": total_tp,
        "FP": total_fp,
        "FN": total_fn,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "mean_iou": float(np.mean(matched_ious)) if matched_ious else 0.0,
        "mean_position_error_px": float(np.mean(position_errors)) if position_errors else 0.0,
        "id_switches": id_switches,
        "tracking_matches": tracked_matches,
        "annotated_frames": len(gt_frames),
        "evaluation_scope": "annotated_frames_only",
    }


def write_metrics_csv(metrics: dict, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([metrics]).to_csv(output_path, index=False)
