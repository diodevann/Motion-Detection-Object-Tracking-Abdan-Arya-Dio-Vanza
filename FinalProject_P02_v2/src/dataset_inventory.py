from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import cv2

VIDEO_EXTENSIONS = {".mov", ".mp4", ".avi", ".mkv", ".m4v"}


def ffprobe_info(path: Path) -> dict:
    if not shutil.which("ffprobe"):
        return {}
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,width,height,avg_frame_rate,r_frame_rate,nb_frames,duration,pix_fmt",
        "-of", "json", str(path),
    ]
    try:
        raw = subprocess.check_output(command, text=True, stderr=subprocess.STDOUT)
        streams = json.loads(raw).get("streams", [])
        return streams[0] if streams else {}
    except Exception:
        return {}


def main() -> int:
    parser = argparse.ArgumentParser(description="Inventaris resolusi/FPS/durasi video dataset.")
    parser.add_argument("--raw-dir", default="dataset/raw")
    parser.add_argument("--output", default="dataset/video_metadata.csv")
    args = parser.parse_args()
    raw_dir = Path(args.raw_dir)
    records = []
    for path in sorted(p for p in raw_dir.iterdir() if p.suffix.lower() in VIDEO_EXTENSIONS):
        cap = cv2.VideoCapture(str(path))
        opened = cap.isOpened()
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) if opened else 0.0
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if opened else 0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0) if opened else 0
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0) if opened else 0
        cap.release()
        probe = ffprobe_info(path)
        duration = float(probe.get("duration") or (frames / fps if fps > 0 else 0.0))
        records.append({
            "file_name": path.name,
            "file_size_mb": round(path.stat().st_size / (1024 * 1024), 3),
            "readable_by_opencv": opened,
            "width": int(probe.get("width") or width),
            "height": int(probe.get("height") or height),
            "codec": probe.get("codec_name", "unknown"),
            "avg_frame_rate": probe.get("avg_frame_rate", f"{fps:.3f}"),
            "fps_opencv": round(fps, 4),
            "frame_count": int(probe.get("nb_frames") or frames),
            "duration_sec": round(duration, 4),
        })
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(out, index=False)
    print(pd.DataFrame(records).to_string(index=False))
    print(f"\nTersimpan: {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
