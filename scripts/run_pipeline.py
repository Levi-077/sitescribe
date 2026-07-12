"""CLI: run the full SiteScribe pipeline on one image.

    python scripts/run_pipeline.py data/site.jpg --backend gemini --viz
"""
from __future__ import annotations

import argparse
import json
import os
import sys

# Make `src/` importable without installing the package.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from sitescribe import SiteScribe  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the SiteScribe safety pipeline.")
    ap.add_argument("image", help="Path to a site image.")
    ap.add_argument("--backend", choices=["gemini", "local", "none"], default="none",
                    help="LLM narration backend (default: none = deterministic report only).")
    ap.add_argument("--no-masks", action="store_true", help="Skip SAM masks (box overlap only).")
    ap.add_argument("--query", default=None, help="Custom natural-language query for the LLM.")
    ap.add_argument("--out", default=None, help="Write the full JSON result to this path.")
    ap.add_argument("--viz", action="store_true", help="Save an annotated image to outputs/.")
    args = ap.parse_args()

    app = SiteScribe(with_masks=not args.no_masks)
    backend = None if args.backend == "none" else args.backend
    kwargs = {"backend": backend}
    if args.query:
        kwargs["user_query"] = args.query

    result = app.analyze(args.image, **kwargs)

    print(json.dumps(result.to_dict(), indent=2))
    if result.narrative:
        print("\n=== AI SAFETY REPORT ===\n" + result.narrative)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(result.to_dict(), fh, indent=2)
        print(f"\nWrote result to {args.out}")

    if args.viz:
        from PIL import Image
        from sitescribe.viz import draw_boxes

        os.makedirs("outputs", exist_ok=True)
        annotated = draw_boxes(Image.open(args.image), result.cascade.detections)
        out_path = os.path.join("outputs", f"annotated_{os.path.basename(args.image)}")
        annotated.save(out_path)
        print(f"Saved annotated image to {out_path}")


if __name__ == "__main__":
    main()
