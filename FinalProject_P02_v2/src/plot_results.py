from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main() -> int:
    parser = argparse.ArgumentParser(description="Buat grafik lintasan dan kecepatan dari tracking.csv.")
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    csv_path = run_dir / "tracking.csv"
    if not csv_path.exists():
        raise SystemExit(f"Tidak ditemukan: {csv_path}")
    df = pd.read_csv(csv_path)
    if df.empty:
        raise SystemExit("tracking.csv kosong; tidak ada lintasan untuk digambar.")

    graph_dir = run_dir / "graphs"
    graph_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    for track_id, group in df.groupby("track_id"):
        observed = group[group["observed"] == 1]
        plot_group = observed if not observed.empty else group
        ax.plot(plot_group["centroid_x"], plot_group["centroid_y"], marker=".", markersize=3, linewidth=1, label=f"ID {track_id}")
        if not plot_group.empty:
            ax.scatter(plot_group["centroid_x"].iloc[0], plot_group["centroid_y"].iloc[0], marker="o", s=35)
    ax.invert_yaxis()
    ax.set_title("Object Trajectory")
    ax.set_xlabel("X (pixel)")
    ax.set_ylabel("Y (pixel)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(graph_dir / "trajectory.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    for track_id, group in df.groupby("track_id"):
        ax.plot(group["time_sec"], group["speed_px_s"], linewidth=1.2, label=f"ID {track_id}")
    ax.set_title("Estimated Object Speed")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Speed (pixel/s)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(graph_dir / "speed_over_time.png", dpi=180)
    plt.close(fig)
    print(f"Grafik disimpan di {graph_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
