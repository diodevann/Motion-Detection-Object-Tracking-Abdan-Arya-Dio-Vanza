from __future__ import annotations

import argparse
import csv
import html
import json
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Iterable

import cv2
import numpy as np
import pandas as pd

from .main import VIDEO_EXTENSIONS, process_video


COMBINATIONS = [
    ("frame_diff", "centroid"),
    ("frame_diff", "lk"),
    ("mog2", "centroid"),
    ("mog2", "lk"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Proses semua video dalam dataset secara batch, simpan semua video hasil "
            "dalam satu folder, dan buat video kompilasi/playlist otomatis."
        )
    )
    parser.add_argument("--raw-dir", default="dataset/raw", help="Folder video input.")
    parser.add_argument("--output-dir", default="results/ALL_VIDEO_RESULTS", help="Satu folder utama seluruh output.")
    parser.add_argument("--detector", choices=["frame_diff", "mog2"], default="mog2")
    parser.add_argument("--tracker", choices=["centroid", "lk"], default="centroid")
    parser.add_argument("--all-combinations", action="store_true", help="Jalankan seluruh 4 kombinasi detector x tracker untuk semua video (44 proses jika ada 11 video).")
    parser.add_argument("--target-fps", type=float, default=30.0)
    parser.add_argument("--max-width", type=int, default=960)
    parser.add_argument("--warmup-seconds", type=float, default=2.0)
    parser.add_argument("--min-area", type=float, default=1600.0)
    parser.add_argument("--threshold", type=int, default=22)
    parser.add_argument("--history", type=int, default=300)
    parser.add_argument("--var-threshold", type=float, default=64.0)
    parser.add_argument("--max-disappeared", type=int, default=12)
    parser.add_argument("--max-distance", type=float, default=150.0)
    parser.add_argument("--limit", type=int, default=0, help="Batasi jumlah video untuk uji coba; 0 = semua video.")
    parser.add_argument("--no-compilation", action="store_true", help="Tidak membuat video kompilasi gabungan.")
    parser.add_argument("--skip-existing", action="store_true", help="Lanjutkan proses: lewati video yang output MP4 dan ringkasan JSON-nya sudah tersedia.")
    parser.add_argument("--keep-work", action="store_true", help="Pertahankan folder kerja sementara untuk debugging.")
    return parser.parse_args()


def load_manifest(raw_dir: Path) -> dict[str, str]:
    manifest_path = raw_dir.parent / "video_manifest.csv"
    manifest: dict[str, str] = {}
    if not manifest_path.exists():
        return manifest
    try:
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                filename = (row.get("file_name") or "").strip()
                scenario = (row.get("scenario") or "").strip()
                if filename:
                    manifest[filename] = scenario
    except (OSError, csv.Error):
        pass
    return manifest


def build_run_args(args: argparse.Namespace, detector: str, tracker: str) -> SimpleNamespace:
    return SimpleNamespace(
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
        no_video=False,
        save_mask=False,
        show=False,
        warmup_frame_diff=1,
    )


def letterbox(frame: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    target_w, target_h = size
    h, w = frame.shape[:2]
    scale = min(target_w / max(w, 1), target_h / max(h, 1))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    x = (target_w - new_w) // 2
    y = (target_h - new_h) // 2
    canvas[y:y + new_h, x:x + new_w] = resized
    return canvas


def title_card(
    size: tuple[int, int],
    index: int,
    total: int,
    filename: str,
    scenario: str,
    detector: str,
    tracker: str,
) -> np.ndarray:
    width, height = size
    card = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.rectangle(card, (0, 0), (width, 12), (70, 190, 90), -1)
    lines = [
        "P02 - MOTION DETECTION & OBJECT TRACKING",
        f"VIDEO {index:02d} / {total:02d}",
        filename,
        scenario or "Scenario: not specified",
        f"Method: {detector.upper()} + {tracker.upper()}",
    ]
    y_positions = [145, 220, 285, 340, 405]
    scales = [0.78, 0.88, 0.68, 0.58, 0.58]
    for text, y, scale in zip(lines, y_positions, scales):
        cv2.putText(card, text[:90], (50, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (245, 245, 245), 2, cv2.LINE_AA)
    cv2.putText(card, "The next clip starts automatically", (50, height - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (170, 170, 170), 1, cv2.LINE_AA)
    return card


def make_compilation(
    clips: list[dict],
    destination: Path,
    fps: float,
    size: tuple[int, int],
    detector: str,
    tracker: str,
) -> bool:
    destination.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(f"Tidak dapat membuat video kompilasi: {destination}")

    total = len(clips)
    count_written = 0
    try:
        for index, clip in enumerate(clips, start=1):
            writer.write(title_card(size, index, total, clip["filename"], clip["scenario"], detector, tracker))
            cap = cv2.VideoCapture(str(clip["path"]))
            if not cap.isOpened():
                print(f"[WARNING] Video hasil tidak dapat dibuka untuk kompilasi: {clip['path']}")
                cap.release()
                continue
            try:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    writer.write(letterbox(frame, size))
                    count_written += 1
            finally:
                cap.release()
            print(f"[COMPILE] {index}/{total}: {clip['filename']}")
    finally:
        writer.release()

    if count_written == 0:
        destination.unlink(missing_ok=True)
        return False
    return True


def write_playlist(output_root: Path, video_files: list[Path], labels: list[str]) -> None:
    playlist = output_root / "PUTAR_SEMUA_VIDEO.m3u"
    with playlist.open("w", encoding="utf-8") as f:
        f.write("#EXTM3U\n")
        for path, label in zip(video_files, labels):
            f.write(f"#EXTINF:-1,{label}\n")
            f.write(path.relative_to(output_root).as_posix() + "\n")

    entries = [
        {"src": path.relative_to(output_root).as_posix(), "label": label}
        for path, label in zip(video_files, labels)
    ]
    entries_json = json.dumps(entries, ensure_ascii=False).replace("</", "<\\/")
    page = f'''<!doctype html>
<html lang="id"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>P02 - Video Hasil</title>
<style>
body{{font-family:Arial,sans-serif;max-width:1100px;margin:28px auto;padding:0 16px;background:#111827;color:#f9fafb}}
video{{width:100%;max-height:70vh;background:#000;border-radius:10px}}button{{padding:10px 16px;margin:8px 6px 8px 0;cursor:pointer}}
#list{{display:grid;gap:8px;margin-top:18px}}.item{{padding:12px;border:1px solid #374151;border-radius:8px;cursor:pointer}}.active{{background:#1f3b31;border-color:#34d399}}
small{{color:#9ca3af}}
</style></head><body>
<h1>Hasil Motion Detection & Object Tracking</h1>
<p><small>Pilih Putar Semua untuk memutar seluruh video hasil secara berurutan. Video berikutnya akan dimulai otomatis.</small></p>
<video id="player" controls playsinline></video><p id="now"></p>
<button onclick="playAll()">Putar Semua</button><button onclick="previous()">Sebelumnya</button><button onclick="next()">Berikutnya</button>
<div id="list"></div>
<script>
const clips={entries_json}; let current=0; const player=document.getElementById('player'); const now=document.getElementById('now'); const list=document.getElementById('list');
function select(i,autoplay=false){{if(i<0||i>=clips.length)return;current=i;player.src=clips[i].src;now.textContent=(i+1)+' / '+clips.length+' — '+clips[i].label;document.querySelectorAll('.item').forEach((e,j)=>e.classList.toggle('active',j===i));if(autoplay)player.play().catch(()=>{{}});}}
function next(){{if(current+1<clips.length)select(current+1,true);else{{player.pause();now.textContent='Semua video selesai diputar.';}}}}
function previous(){{select(Math.max(0,current-1),true);}}
function playAll(){{select(0,true);}}
clips.forEach((clip,i)=>{{const e=document.createElement('div');e.className='item';e.textContent=(i+1)+'. '+clip.label;e.onclick=()=>select(i,true);list.appendChild(e);}});
player.addEventListener('ended',next); if(clips.length)select(0,false);
</script></body></html>'''
    (output_root / "index.html").write_text(page, encoding="utf-8")


def main() -> int:
    args = parse_args()
    raw_dir = Path(args.raw_dir)
    output_root = Path(args.output_dir)
    videos = sorted(p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)
    if args.limit > 0:
        videos = videos[:args.limit]
    if not videos:
        print(f"[ERROR] Tidak ada video pada: {raw_dir.resolve()}", file=sys.stderr)
        return 1

    output_root.mkdir(parents=True, exist_ok=True)
    videos_dir = output_root / "videos"
    data_dir = output_root / "data"
    summaries_dir = output_root / "summaries"
    compilations_dir = output_root / "compilations"
    for directory in (videos_dir, data_dir, summaries_dir, compilations_dir):
        directory.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest(raw_dir)
    combinations = COMBINATIONS if args.all_combinations else [(args.detector, args.tracker)]
    summary_rows: list[dict] = []
    playlist_paths: list[Path] = []
    playlist_labels: list[str] = []
    combo_clips: dict[tuple[str, str], list[dict]] = {}
    run_counter = 0
    failures: list[dict] = []
    run_total = len(videos) * len(combinations)

    print("=" * 72)
    print(f"P02 BATCH PROCESSOR | {len(videos)} video x {len(combinations)} konfigurasi = {run_total} proses")
    print(f"Output utama: {output_root.resolve()}")
    print("=" * 72)

    work_root = output_root / "_temporary_work"
    work_root.mkdir(exist_ok=True)
    try:
        for detector, tracker in combinations:
            key = (detector, tracker)
            combo_clips[key] = []
            for video_index, video_path in enumerate(videos, start=1):
                run_counter += 1
                run_key = f"{video_index:02d}_{video_path.stem}_{detector}_{tracker}"
                work_dir = work_root / run_key
                final_clip = videos_dir / f"{run_key}.mp4"
                saved_summary = summaries_dir / f"{run_key}_summary.json"
                args_for_run = build_run_args(args, detector, tracker)
                print(f"\n[{run_counter}/{run_total}] {video_path.name} | {detector} + {tracker}")
                started = time.perf_counter()
                try:
                    if args.skip_existing and final_clip.exists() and saved_summary.exists():
                        with saved_summary.open("r", encoding="utf-8") as f:
                            result = json.load(f)
                        processing = result["processing"]
                        scenario = manifest.get(video_path.name, "")
                        summary_rows.append({
                            "video_index": video_index, "video": video_path.name, "scenario": scenario,
                            "detector": detector, "tracker": tracker,
                            "frames_processed": processing["frames_processed"],
                            "unique_track_ids": processing["unique_track_ids"],
                            "detection_rows": processing["detection_rows"],
                            "algorithm_processing_fps": processing["algorithm_processing_fps"],
                            "end_to_end_fps": processing["end_to_end_fps"],
                            "wall_time_sec": processing["wall_time_sec"],
                            "result_video": final_clip.relative_to(output_root).as_posix(), "status": "OK (reused)"
                        })
                        clip_info = {"path": final_clip, "filename": video_path.name, "scenario": scenario}
                        combo_clips[key].append(clip_info)
                        playlist_paths.append(final_clip)
                        playlist_labels.append(f"{video_path.name} | {detector} + {tracker}")
                        print(f"[SKIP] Output sudah tersedia: {final_clip.name}")
                        continue

                    result = process_video(video_path, args_for_run, work_dir)
                    clip_path = work_dir / "annotated.mp4"
                    if not clip_path.exists():
                        raise RuntimeError("Output annotated.mp4 tidak ditemukan.")

                    shutil.copy2(clip_path, final_clip)
                    for csv_name, prefix in (("detections.csv", "detections"), ("tracking.csv", "tracking"), ("metrics.csv", "metrics")):
                        source = work_dir / csv_name
                        if source.exists():
                            shutil.copy2(source, data_dir / f"{run_key}_{prefix}.csv")
                    summary_path = work_dir / "summary.json"
                    if summary_path.exists():
                        shutil.copy2(summary_path, summaries_dir / f"{run_key}_summary.json")

                    processing = result["processing"]
                    scenario = manifest.get(video_path.name, "")
                    row = {
                        "video_index": video_index,
                        "video": video_path.name,
                        "scenario": scenario,
                        "detector": detector,
                        "tracker": tracker,
                        "frames_processed": processing["frames_processed"],
                        "unique_track_ids": processing["unique_track_ids"],
                        "detection_rows": processing["detection_rows"],
                        "algorithm_processing_fps": processing["algorithm_processing_fps"],
                        "end_to_end_fps": processing["end_to_end_fps"],
                        "wall_time_sec": processing["wall_time_sec"],
                        "result_video": final_clip.relative_to(output_root).as_posix(),
                        "status": "OK",
                    }
                    summary_rows.append(row)
                    clip_info = {"path": final_clip, "filename": video_path.name, "scenario": scenario}
                    combo_clips[key].append(clip_info)
                    playlist_paths.append(final_clip)
                    playlist_labels.append(f"{video_path.name} | {detector} + {tracker}")
                    print(
                        f"[DONE] {final_clip.name} | {processing['frames_processed']} frame | "
                        f"{processing['end_to_end_fps']:.2f} FPS | {time.perf_counter()-started:.1f}s"
                    )
                except Exception as exc:
                    failures.append({"video": video_path.name, "detector": detector, "tracker": tracker, "error": str(exc)})
                    print(f"[FAILED] {video_path.name}: {exc}", file=sys.stderr)
                finally:
                    if not args.keep_work:
                        shutil.rmtree(work_dir, ignore_errors=True)

        if summary_rows:
            pd.DataFrame(summary_rows).to_csv(output_root / "batch_summary.csv", index=False)
        if failures:
            pd.DataFrame(failures).to_csv(output_root / "failed_runs.csv", index=False)

        compilation_files: list[Path] = []
        if not args.no_compilation:
            size = (args.max_width, int(round(args.max_width * 9 / 16)))
            for (detector, tracker), clips in combo_clips.items():
                if not clips:
                    continue
                destination = compilations_dir / f"ALL_{detector.upper()}_{tracker.upper()}.mp4"
                try:
                    ok = make_compilation(clips, destination, args.target_fps, size, detector, tracker)
                    if ok:
                        compilation_files.append(destination)
                except Exception as exc:
                    print(f"[WARNING] Gagal membuat kompilasi {destination.name}: {exc}")
            if args.all_combinations and len(compilation_files) > 1:
                all_clips = []
                for key in combinations:
                    all_clips.extend(combo_clips.get(key, []))
                master = compilations_dir / "ALL_44_EXPERIMENTS.mp4"
                try:
                    if make_compilation(all_clips, master, args.target_fps, size, "all-combinations", "all-trackers"):
                        compilation_files.append(master)
                except Exception as exc:
                    print(f"[WARNING] Gagal membuat kompilasi seluruh eksperimen: {exc}")

        # A VLC playlist automatically advances through all individual result clips.
        if playlist_paths:
            write_playlist(output_root, playlist_paths, playlist_labels)

        if compilation_files:
            print("\nVideo kompilasi:")
            for path in compilation_files:
                print(f" - {path}")
        print(f"\nSelesai. Berhasil: {len(summary_rows)} | Gagal: {len(failures)}")
        print(f"Seluruh video hasil ada di: {videos_dir.resolve()}")
        print(f"Buka index.html atau PUTAR_SEMUA_VIDEO.m3u di folder output untuk playlist.")
        return 0 if summary_rows else 1
    finally:
        if not args.keep_work:
            shutil.rmtree(work_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
