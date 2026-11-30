from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .evaluation import evaluate_run, write_metrics_csv


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluasi hasil P02 terhadap anotasi ground truth.")
    parser.add_argument("--run-dir", required=True, help="Folder output hasil python -m src.main")
    parser.add_argument("--gt", required=True, help="CSV anotasi: frame,object_id,xmin,ymin,xmax,ymax")
    parser.add_argument("--iou", type=float, default=0.5)
    args = parser.parse_args()

    metrics = evaluate_run(Path(args.run_dir), Path(args.gt), args.iou)
    out_path = Path(args.run_dir) / "ground_truth_metrics.csv"
    write_metrics_csv(metrics, out_path)
    print(pd.DataFrame([metrics]).to_string(index=False))
    print(f"\nDisimpan: {out_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
