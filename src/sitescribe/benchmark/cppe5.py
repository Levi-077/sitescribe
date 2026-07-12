"""CPPE-5 benchmark runner.

Loads the CPPE-5 dataset (Construction/medical PPE — Coverall, Face_Shield,
Gloves, Goggles, Mask) from the HuggingFace Hub, runs a detector over a split,
and scores per-class Precision/Recall/F1 at IoU 0.5.

CPPE-5's native classes are PPE items, so by default we benchmark the raw
detector against them. `class_prompts` lets you remap the open-vocabulary prompt
strings if you want to evaluate SiteScribe's own worker/helmet vocabulary.
"""
from __future__ import annotations

from typing import Callable, Optional

from ..config import CONFIG, Config
from .metrics import DetectionEvaluator

# CPPE-5 category id -> name (as published on the Hub).
CPPE5_LABELS = {0: "Coverall", 1: "Face_Shield", 2: "Gloves", 3: "Goggles", 4: "Mask"}


def _coco_to_xyxy(bbox) -> list[float]:
    # CPPE-5 stores COCO boxes: [x, y, w, h] -> [x1, y1, x2, y2].
    x, y, w, h = bbox
    return [x, y, x + w, y + h]


def run_cppe5(
    detect_fn: Callable,
    config: Config = CONFIG,
    limit: Optional[int] = None,
    class_prompts: Optional[list[str]] = None,
) -> dict:
    """Benchmark `detect_fn` on CPPE-5.

    `detect_fn(pil_image, prompts) -> list[(label, score, box_xyxy)]`.
    Returns the metrics dict from `DetectionEvaluator.report()`.
    """
    from datasets import load_dataset

    ds = load_dataset(config.benchmark.dataset, split=config.benchmark.split)
    prompts = class_prompts or list(CPPE5_LABELS.values())
    evaluator = DetectionEvaluator(iou_threshold=config.benchmark.iou_threshold)

    for i, sample in enumerate(ds):
        if limit is not None and i >= limit:
            break
        image = sample["image"]
        objects = sample["objects"]
        gts = [
            (CPPE5_LABELS.get(cat, str(cat)), _coco_to_xyxy(bbox))
            for cat, bbox in zip(objects["category"], objects["bbox"])
        ]
        preds = detect_fn(image, prompts)
        evaluator.add_image(preds, gts)

    return evaluator.report()


def dino_detect_fn(config: Config = CONFIG) -> Callable:
    """Adapter that exposes DinoDetector as a benchmark `detect_fn`."""
    from ..perception.dino import DinoDetector

    detector = DinoDetector(config)

    def _fn(image, prompts):
        dets = detector.detect(image, threshold=config.detection.verifier_threshold)
        return [(d.label, d.score, d.box) for d in dets]

    return _fn
