from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from .main import VIDEO_EXTENSIONS, process_video


def main() -> int:
    parser = argparse.ArgumentParser(description="Jalankan matriks eksperimen 2 detector x 2 tracker pada seluruh video.")
    parser.add_argument("--raw-dir", default="dataset/raw")
    parser.add_argument("--output-dir", default="results/matrix")
    parser.add_argument("--target-fps", type=float, default=30.0)
    parser.add_argument("--max-width", type=int, default=960)
    parser.add_argument("--warmup-seconds", type=float, default=2.0)
    parser.add_argument("--min-area", type=float, default=1600.0)
    parser.add_argument("--threshold", type=int, default=22)
    parser.add_argument("--history", type=int, default=300)
    parser.add_argument("--var-threshold", type=float, default=64.0)
    parser.add_argument("--max-disappeared", type=int, default=12)
    parser.add_argument("--max-distance", type=float, default=150.0)
    parser.add_argument("--save-mask", action="store_true")
    parser.add_argument("--save-videos", action="store_true", help="Simpan 44 annotated.mp4; default tidak menyimpan video agar hemat disk.")
    parser.add_argument("--limit", type=int, default=0, help="Untuk uji coba; 0 berarti semua video.")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    output_root = Path(args.output_dir)
    videos = sorted(p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)
    if args.limit > 0:
        videos = videos[: args.limit]
    if not videos:
        raise SystemExit(f"Tidak ada video pada {raw_dir.resolve()}")

    records = []
    for video in videos:
        for detector in ("frame_diff", "mog2"):
            for tracker in ("centroid", "lk"):
                run_name = f"{video.stem}_{detector}_{tracker}"
                out_dir = output_root / run_name
                run_args = SimpleNamespace(
                    detector=detector,
                    tracker=tracker,
                    target_fps=args.target_fps,
                    max_width=args.max_width,
                    threshold=args.threshold,
                    history=args.history,
                    var_threshold=args.var_threshold,
                    learning_rate=-1.0,
                    warmup_seconds=args.warmup_seconds,
                    min_area=args.min_area,
                    max_disappeared=args.max_disappeared,
                    max_distance=args.max_distance,
                    no_clahe=False,
                    no_video=not args.save_videos,
                    save_mask=args.save_mask,
                    show=False,
                    warmup_frame_diff=1,
                )
                print(f"\n=== {video.name} | {detector} + {tracker} ===")
                result = process_video(video, run_args, out_dir)
                proc = result["processing"]
                records.append({
                    "video": video.name,
                    "detector": detector,
                    "tracker": tracker,
                    "frames_processed": proc["frames_processed"],
                    "unique_track_ids": proc["unique_track_ids"],
                    "detection_rows": proc["detection_rows"],
                    "algorithm_processing_fps": proc["algorithm_processing_fps"],
                    "end_to_end_fps": proc["end_to_end_fps"],
                    "wall_time_sec": proc["wall_time_sec"],
                    "output_dir": str(out_dir),
                })

    output_root.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(records)
    summary.to_csv(output_root / "matrix_summary.csv", index=False)
    grouped = summary.groupby(["detector", "tracker"], as_index=False).agg(
        mean_algorithm_fps=("algorithm_processing_fps", "mean"),
        mean_end_to_end_fps=("end_to_end_fps", "mean"),
        mean_track_ids=("unique_track_ids", "mean"),
    )
    grouped.to_csv(output_root / "matrix_aggregate.csv", index=False)
    print(f"\nSelesai. Ringkasan disimpan di: {output_root.resolve()}")
    print(grouped.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
