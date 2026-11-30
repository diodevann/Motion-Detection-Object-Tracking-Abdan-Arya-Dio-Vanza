from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import cv2
import numpy as np
import pandas as pd

from .detectors import FrameDifferencingDetector, MOG2Detector, extract_detections
from .trackers import CentroidTracker, LucasKanadeTracker, Track


VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="P02 Motion Detection & Object Tracking — proses satu video offline."
    )
    parser.add_argument("--video", required=True, help="Path video atau 'all' untuk semua video di dataset/raw.")
    parser.add_argument("--detector", choices=["frame_diff", "mog2"], default="mog2")
    parser.add_argument("--tracker", choices=["centroid", "lk"], default="centroid")
    parser.add_argument("--output", default=None, help="Folder output. Default: results/<video>_<detector>_<tracker>.")
    parser.add_argument("--target-fps", type=float, default=30.0, help="FPS pemrosesan; video 60 FPS akan disampling menjadi 30 FPS.")
    parser.add_argument("--max-width", type=int, default=960, help="Lebar maksimum frame pemrosesan; rasio aspek dipertahankan.")
    parser.add_argument("--threshold", type=int, default=22, help="Threshold Frame Differencing.")
    parser.add_argument("--history", type=int, default=300, help="History MOG2.")
    parser.add_argument("--var-threshold", type=float, default=64.0, help="varThreshold MOG2.")
    parser.add_argument("--learning-rate", type=float, default=-1.0, help="Learning rate MOG2 (-1 = OpenCV otomatis).")
    parser.add_argument("--warmup-seconds", type=float, default=2.0, help="MOG2 warm-up awal; mask pada durasi ini tidak dievaluasi.")
    parser.add_argument("--min-area", type=float, default=1600.0, help="Luas kontur minimum dalam piksel pada frame proses.")
    parser.add_argument("--max-disappeared", type=int, default=12, help="Jumlah frame proses objek boleh hilang sebelum ID dihapus.")
    parser.add_argument("--max-distance", type=float, default=150.0, help="Batas jarak pencocokan centroid (piksel).")
    parser.add_argument("--no-clahe", action="store_true", help="Matikan CLAHE pada Frame Differencing.")
    parser.add_argument("--show", action="store_true", help="Tampilkan jendela preview selama proses.")
    parser.add_argument("--no-video", action="store_true", help="Jangan simpan annotated.mp4; CSV dan ringkasan tetap dibuat.")
    parser.add_argument("--save-mask", action="store_true", help="Simpan video mask foreground untuk analisis.")
    parser.add_argument("--warmup-frame-diff", type=int, default=1, help="Jumlah frame awal Frame Differencing untuk inisialisasi.")
    return parser.parse_args()


def get_video_files(video_arg: str) -> List[Path]:
    if video_arg.lower() == "all":
        raw_dir = Path("dataset/raw")
        files = sorted(p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)
        if not files:
            raise FileNotFoundError(f"Tidak ada video di {raw_dir.resolve()}")
        return files
    path = Path(video_arg)
    if not path.exists():
        raise FileNotFoundError(f"File video tidak ditemukan: {path.resolve()}")
    return [path]


def resize_frame(frame: np.ndarray, max_width: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if max_width <= 0 or w <= max_width:
        return frame
    new_h = int(round(h * (max_width / float(w))))
    return cv2.resize(frame, (max_width, new_h), interpolation=cv2.INTER_AREA)


def create_detector(args: argparse.Namespace):
    if args.detector == "frame_diff":
        return FrameDifferencingDetector(
            threshold=args.threshold,
            min_area=args.min_area,
            use_clahe=not args.no_clahe,
        )
    return MOG2Detector(
        history=args.history,
        var_threshold=args.var_threshold,
        min_area=args.min_area,
        learning_rate=args.learning_rate,
    )


def create_tracker(args: argparse.Namespace):
    if args.tracker == "centroid":
        return CentroidTracker(args.max_disappeared, args.max_distance)
    return LucasKanadeTracker(args.max_disappeared, args.max_distance)


def draw_overlay(
    frame: np.ndarray,
    tracks: List[Track],
    frame_index: int,
    time_sec: float,
    detector_name: str,
    tracker_name: str,
) -> np.ndarray:
    output = frame.copy()
    for track in tracks:
        x, y, w, h = [int(round(v)) for v in track.bbox]
        color = (50, 220, 50) if track.observed else (0, 190, 255)
        x = max(0, x); y = max(0, y)
        cv2.rectangle(output, (x, y), (max(x + 1, x + w), max(y + 1, y + h)), color, 2)
        cx, cy = int(round(track.centroid[0])), int(round(track.centroid[1]))
        cv2.circle(output, (cx, cy), 4, (0, 0, 255), -1)
        status = "DET" if track.observed else "FLOW/PRED"
        label = f"ID {track.track_id} | {status}"
        cv2.putText(output, label, (x, max(18, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2, cv2.LINE_AA)
        cv2.putText(
            output,
            f"v={track.speed:.1f} px/s",
            (x, min(output.shape[0] - 8, y + h + 19)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            1,
            cv2.LINE_AA,
        )

    info = f"{detector_name} + {tracker_name} | frame {frame_index} | t={time_sec:.2f}s"
    cv2.rectangle(output, (0, 0), (output.shape[1], 34), (20, 20, 20), -1)
    cv2.putText(output, info, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (245, 245, 245), 1, cv2.LINE_AA)
    return output


def process_video(video_path: Path, args: argparse.Namespace, output_dir: Optional[Path] = None) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(
            f"OpenCV gagal membuka {video_path}. Pastikan FFmpeg/codec HEVC tersedia; bila perlu konversi ke MP4 H.264."
        )

    source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    source_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    source_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    source_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if source_fps <= 0:
        source_fps = 30.0
    source_duration = source_frames / source_fps if source_frames > 0 else 0.0

    if output_dir is None:
        output_dir = Path("results") / f"{video_path.stem}_{args.detector}_{args.tracker}"
    output_dir.mkdir(parents=True, exist_ok=True)

    detector = create_detector(args)
    tracker = create_tracker(args)
    is_lk = args.tracker == "lk"
    warmup_frames = int(round(max(0.0, args.warmup_seconds) * args.target_fps))

    video_writer = None
    mask_writer = None
    output_video_path = output_dir / "annotated.mp4"
    mask_video_path = output_dir / "foreground_mask.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    detection_rows: List[dict] = []
    tracking_rows: List[dict] = []
    timing_samples: List[float] = []
    processed_index = -1
    source_index = -1
    next_sample_time = 0.0
    last_timestamp = 0.0
    total_tracks_seen = set()
    warmup_applied = 0

    start_all = time.perf_counter()
    try:
        while True:
            ok, source_frame = cap.read()
            if not ok:
                break
            source_index += 1
            timestamp = source_index / source_fps

            # Uniform time sampling: e.g. ~60 FPS input -> ~30 FPS processing.
            if timestamp + 1e-9 < next_sample_time:
                continue
            next_sample_time += 1.0 / max(args.target_fps, 1.0)

            frame = resize_frame(source_frame, args.max_width)
            processed_index += 1
            dt = (timestamp - last_timestamp) if processed_index > 0 else 1.0 / args.target_fps
            if dt <= 0 or dt > 1.0:
                dt = 1.0 / args.target_fps
            last_timestamp = timestamp

            t0 = time.perf_counter()
            if args.detector == "frame_diff":
                mask = detector.apply(frame)
                if processed_index < max(0, args.warmup_frame_diff):
                    mask[:] = 0
            else:
                is_warmup = processed_index < warmup_frames
                mask = detector.apply(frame, warmup=is_warmup)
                if is_warmup:
                    warmup_applied += 1

            detections = extract_detections(mask, min_area=args.min_area)
            if is_lk:
                tracks = tracker.update_with_frame(frame, detections, dt)
            else:
                tracks = tracker.update(detections, dt)

            elapsed = time.perf_counter() - t0
            timing_samples.append(elapsed)

            for track in tracks:
                total_tracks_seen.add(track.track_id)
                x, y, w, h = track.bbox
                row = {
                    "frame": processed_index,
                    "time_sec": timestamp,
                    "track_id": track.track_id,
                    "xmin": round(float(x), 3),
                    "ymin": round(float(y), 3),
                    "xmax": round(float(x + w), 3),
                    "ymax": round(float(y + h), 3),
                    "centroid_x": round(float(track.centroid[0]), 3),
                    "centroid_y": round(float(track.centroid[1]), 3),
                    "vx_px_s": round(float(track.velocity[0]), 3),
                    "vy_px_s": round(float(track.velocity[1]), 3),
                    "speed_px_s": round(float(track.speed), 3),
                    "observed": int(bool(track.observed)),
                    "disappeared_frames": int(track.disappeared),
                    "age_frames": int(track.age),
                    "hits": int(track.hits),
                }
                tracking_rows.append(row)
                if track.observed:
                    detection_rows.append(row.copy())

            annotated = draw_overlay(frame, tracks, processed_index, timestamp, args.detector, args.tracker)
            if not args.no_video:
                if video_writer is None:
                    out_h, out_w = annotated.shape[:2]
                    video_writer = cv2.VideoWriter(str(output_video_path), fourcc, args.target_fps, (out_w, out_h))
                    if not video_writer.isOpened():
                        raise RuntimeError("Gagal membuat annotated.mp4. Periksa codec/izin folder output.")
                video_writer.write(annotated)
            if args.save_mask:
                mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
                if mask_writer is None:
                    mask_writer = cv2.VideoWriter(str(mask_video_path), fourcc, args.target_fps, (mask_bgr.shape[1], mask_bgr.shape[0]))
                mask_writer.write(mask_bgr)

            if args.show:
                cv2.imshow("P02 Motion Detection & Object Tracking", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
    finally:
        cap.release()
        if video_writer is not None:
            video_writer.release()
        if mask_writer is not None:
            mask_writer.release()
        if args.show:
            cv2.destroyAllWindows()

    elapsed_total = time.perf_counter() - start_all
    frames_processed = processed_index + 1
    processing_fps = frames_processed / max(sum(timing_samples), 1e-9) if timing_samples else 0.0
    wall_fps = frames_processed / max(elapsed_total, 1e-9)
    avg_frame_ms = float(np.mean(timing_samples) * 1000.0) if timing_samples else 0.0

    csv_columns = [
        "frame", "time_sec", "track_id", "xmin", "ymin", "xmax", "ymax",
        "centroid_x", "centroid_y", "vx_px_s", "vy_px_s", "speed_px_s",
        "observed", "disappeared_frames", "age_frames", "hits",
    ]
    detections_df = pd.DataFrame(detection_rows, columns=csv_columns)
    tracks_df = pd.DataFrame(tracking_rows, columns=csv_columns)
    detections_df.to_csv(output_dir / "detections.csv", index=False)
    tracks_df.to_csv(output_dir / "tracking.csv", index=False)

    summary = {
        "video": video_path.name,
        "video_path": str(video_path),
        "detector": args.detector,
        "tracker": args.tracker,
        "source": {
            "width": source_width,
            "height": source_height,
            "fps_reported": source_fps,
            "frame_count_reported": source_frames,
            "duration_sec_reported": round(source_duration, 4),
        },
        "processing": {
            "max_width": args.max_width,
            "target_fps": args.target_fps,
            "frames_processed": frames_processed,
            "warmup_frames": warmup_applied,
            "average_frame_processing_ms": round(avg_frame_ms, 4),
            "algorithm_processing_fps": round(processing_fps, 3),
            "end_to_end_fps": round(wall_fps, 3),
            "wall_time_sec": round(elapsed_total, 4),
            "unique_track_ids": len(total_tracks_seen),
            "detection_rows": len(detection_rows),
            "tracking_rows": len(tracking_rows),
        },
        "parameters": {
            "threshold": args.threshold,
            "history": args.history,
            "var_threshold": args.var_threshold,
            "learning_rate": args.learning_rate,
            "warmup_seconds": args.warmup_seconds,
            "min_area": args.min_area,
            "max_disappeared": args.max_disappeared,
            "max_distance": args.max_distance,
        },
        "notes": [
            "Detektor berbasis gerakan/foreground; tidak mengenali kelas manusia secara semantik.",
            "Algorithm processing FPS hanya menghitung waktu detector+tracker, sedangkan end-to-end FPS memasukkan I/O, resize, dan penulisan output.",
            "Precision/recall/F1 belum dihitung tanpa anotasi ground truth.",
        ],
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    run_metric = {
        "video": video_path.name,
        "detector": args.detector,
        "tracker": args.tracker,
        "frames_processed": frames_processed,
        "unique_track_ids": len(total_tracks_seen),
        "detection_rows": len(detection_rows),
        "average_frame_processing_ms": avg_frame_ms,
        "algorithm_processing_fps": processing_fps,
        "end_to_end_fps": wall_fps,
        "wall_time_sec": elapsed_total,
        "precision": np.nan,
        "recall": np.nan,
        "f1_score": np.nan,
        "position_error_px": np.nan,
    }
    pd.DataFrame([run_metric]).to_csv(output_dir / "metrics.csv", index=False)
    return {**summary, "output_dir": str(output_dir.resolve())}


def main() -> int:
    args = parse_args()
    try:
        video_paths = get_video_files(args.video)
        results = []
        for video_path in video_paths:
            out = Path(args.output) if args.output and len(video_paths) == 1 else None
            print(f"\n[PROCESS] {video_path.name} | {args.detector} + {args.tracker}")
            result = process_video(video_path, args, out)
            results.append(result)
            proc = result["processing"]
            print(
                f"[DONE] {result['output_dir']} | frames={proc['frames_processed']} | "
                f"algorithm FPS={proc['algorithm_processing_fps']:.2f} | "
                f"end-to-end FPS={proc['end_to_end_fps']:.2f}"
            )
        if len(results) > 1:
            master = pd.DataFrame([
                {
                    "video": r["video"],
                    "detector": r["detector"],
                    "tracker": r["tracker"],
                    "frames_processed": r["processing"]["frames_processed"],
                    "algorithm_processing_fps": r["processing"]["algorithm_processing_fps"],
                    "end_to_end_fps": r["processing"]["end_to_end_fps"],
                    "unique_track_ids": r["processing"]["unique_track_ids"],
                }
                for r in results
            ])
            Path("results").mkdir(exist_ok=True)
            master.to_csv("results/batch_summary.csv", index=False)
            print("\nRingkasan batch: results/batch_summary.csv")
        return 0
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
