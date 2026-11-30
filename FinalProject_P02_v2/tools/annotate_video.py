from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

import cv2


def resize_frame(frame, max_width: int):
    h, w = frame.shape[:2]
    if max_width <= 0 or w <= max_width:
        return frame
    nh = int(round(h * max_width / w))
    return cv2.resize(frame, (max_width, nh), interpolation=cv2.INTER_AREA)


class Annotator:
    def __init__(self, frames, rows: List[dict], selected_id: int = 1):
        self.frames = frames
        self.rows = rows
        self.index = 0
        self.selected_id = selected_id
        self.drawing = False
        self.start = None
        self.current_rect = None
        self.window = "P02 Ground Truth Annotator"

    def mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start = (x, y)
            self.current_rect = None
        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            x0, y0 = self.start
            self.current_rect = (min(x0, x), min(y0, y), max(x0, x), max(y0, y))
        elif event == cv2.EVENT_LBUTTONUP and self.drawing:
            self.drawing = False
            x0, y0 = self.start
            rect = (min(x0, x), min(y0, y), max(x0, x), max(y0, y))
            if rect[2] - rect[0] >= 5 and rect[3] - rect[1] >= 5:
                frame_index, time_sec, image_path = self.frames[self.index]
                self.rows.append({
                    "frame": frame_index,
                    "time_sec": round(time_sec, 4),
                    "object_id": self.selected_id,
                    "xmin": rect[0], "ymin": rect[1], "xmax": rect[2], "ymax": rect[3],
                    "image_file": image_path.name,
                })
            self.current_rect = None

    def render(self):
        frame_index, time_sec, image_path = self.frames[self.index]
        image = cv2.imread(str(image_path))
        if image is None:
            return None
        for row in self.rows:
            if int(row["frame"]) == frame_index:
                color = (40, 220, 40)
                p1 = (int(row["xmin"]), int(row["ymin"]))
                p2 = (int(row["xmax"]), int(row["ymax"]))
                cv2.rectangle(image, p1, p2, color, 2)
                cv2.putText(image, f"GT ID {row['object_id']}", (p1[0], max(18, p1[1]-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        if self.current_rect is not None:
            x1, y1, x2, y2 = self.current_rect
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 200, 255), 2)
        help_text = f"frame={frame_index} t={time_sec:.2f}s | selected ID={self.selected_id} | boxes={sum(int(r['frame'])==frame_index for r in self.rows)}"
        cv2.rectangle(image, (0, 0), (image.shape[1], 58), (20, 20, 20), -1)
        cv2.putText(image, help_text, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1)
        cv2.putText(image, "1-9: ID | drag: bbox | n/space: next | p: previous | u: undo | s: save | q: quit", (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (220,220,220), 1)
        return image


def main():
    parser = argparse.ArgumentParser(description="Anotasi bounding box ground truth secara manual dengan mouse.")
    parser.add_argument("--video", required=True)
    parser.add_argument("--output", default=None, help="Default: dataset/annotations/<nama_video>.csv")
    parser.add_argument("--frames-dir", default=None, help="Default: dataset/annotations/frames/<nama_video>")
    parser.add_argument("--target-fps", type=float, default=30.0)
    parser.add_argument("--annotation-fps", type=float, default=2.0, help="Frekuensi sampel anotasi, misalnya 2 frame/detik.")
    parser.add_argument("--max-width", type=int, default=960)
    args = parser.parse_args()

    video_path = Path(args.video)
    output_csv = Path(args.output) if args.output else Path("dataset/annotations") / f"{video_path.stem}.csv"
    frames_dir = Path(args.frames_dir) if args.frames_dir else Path("dataset/annotations/frames") / video_path.stem
    frames_dir.mkdir(parents=True, exist_ok=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"Tidak bisa membuka video: {video_path}")
    source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frames = []
    source_index = -1
    processed_index = -1
    next_time = 0.0
    annotation_step = max(1, int(round(args.target_fps / max(args.annotation_fps, 0.1))))
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            source_index += 1
            time_sec = source_index / source_fps
            if time_sec + 1e-9 < next_time:
                continue
            next_time += 1.0 / max(args.target_fps, 1.0)
            processed_index += 1
            if processed_index % annotation_step != 0:
                continue
            frame = resize_frame(frame, args.max_width)
            path = frames_dir / f"frame_{processed_index:06d}.jpg"
            cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            frames.append((processed_index, time_sec, path))
    finally:
        cap.release()

    if not frames:
        raise SystemExit("Tidak ada frame sampel yang berhasil diekstrak.")

    rows: List[dict] = []
    annotator = Annotator(frames, rows)
    cv2.namedWindow(annotator.window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(annotator.window, annotator.mouse)
    print("Petunjuk: tekan angka 1-9 untuk ID objek; drag pada manusia untuk membuat bounding box.")
    print("Tekan n/space untuk maju, p untuk mundur, u untuk undo, e untuk tandai frame kosong, s untuk save, q untuk keluar.")
    while True:
        image = annotator.render()
        if image is None:
            break
        cv2.imshow(annotator.window, image)
        key = cv2.waitKey(0) & 0xFF
        if key in [ord("q"), 27]:
            break
        elif key in [ord("n"), 32]:
            annotator.index = min(len(frames) - 1, annotator.index + 1)
        elif key == ord("p"):
            annotator.index = max(0, annotator.index - 1)
        elif key == ord("u"):
            frame_idx = frames[annotator.index][0]
            indices = [i for i, row in enumerate(rows) if int(row["frame"]) == frame_idx]
            if indices:
                rows.pop(indices[-1])
        elif key == ord("e"):
            frame_idx, time_sec, image_path = frames[annotator.index]
            # Explicitly mark an annotated frame with no visible person.
            rows[:] = [r for r in rows if not (int(r["frame"]) == frame_idx and str(r["object_id"]) == "0")]
            if not any(int(r["frame"]) == frame_idx for r in rows):
                rows.append({"frame": frame_idx, "time_sec": round(time_sec, 4), "object_id": 0,
                             "xmin": 0, "ymin": 0, "xmax": 0, "ymax": 0, "image_file": image_path.name})
        elif key == ord("s"):
            break
        elif ord("1") <= key <= ord("9"):
            annotator.selected_id = int(chr(key))
    cv2.destroyAllWindows()

    with output_csv.open("w", newline="", encoding="utf-8") as f:
        fields = ["frame", "time_sec", "object_id", "xmin", "ymin", "xmax", "ymax", "image_file"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (int(r["frame"]), int(r["object_id"]))))
    print(f"Anotasi tersimpan: {output_csv.resolve()}")
    print(f"Frame sampel tersimpan: {frames_dir.resolve()}")
    print(f"Jumlah bounding box: {len(rows)}")


if __name__ == "__main__":
    main()
