"""CLI: benchmark the detector on CPPE-5 (per-class P/R/F1 @ IoU 0.5).

    python scripts/run_benchmark.py --limit 50 --out outputs/cppe5_metrics.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from sitescribe.benchmark import dino_detect_fn, run_cppe5  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark SiteScribe detection on CPPE-5.")
    ap.add_argument("--limit", type=int, default=None, help="Max images to evaluate.")
    ap.add_argument("--out", default=None, help="Write the metrics JSON to this path.")
    args = ap.parse_args()

    print("Running CPPE-5 benchmark (this downloads the dataset + model on first run)...")
    metrics = run_cppe5(dino_detect_fn(), limit=args.limit)

    print(json.dumps(metrics, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(metrics, fh, indent=2)
        print(f"\nWrote metrics to {args.out}")


if __name__ == "__main__":
    main()
