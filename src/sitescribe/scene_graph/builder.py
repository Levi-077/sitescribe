"""Layer 2 — build a structured scene graph from raw detections.

Merges the deterministic logic from the original `scene_graph.py` (box overlap)
and `grounded_sam.py` (pixel-mask overlap). The output is a plain, auditable
dict: every worker node records whether it is wearing a helmet and *why*
(which helmet, what evidence), so a human can verify the LLM's later report.
"""
from __future__ import annotations

import numpy as np

from ..config import CONFIG, Config
from ..types import Detection, SceneGraph


def _box_iou(a, b) -> float:
    x_left, y_top = max(a[0], b[0]), max(a[1], b[1])
    x_right, y_bottom = min(a[2], b[2]), min(a[3], b[3])
    if x_right <= x_left or y_bottom <= y_top:
        return 0.0
    inter = (x_right - x_left) * (y_bottom - y_top)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _mask_overlap_px(a: np.ndarray, b: np.ndarray) -> int:
    if a is None or b is None or a.shape != b.shape:
        return 0
    return int(np.count_nonzero(np.logical_and(a, b)))


class SceneGraphBuilder:
    """Turns a flat detection list into worker/machinery relationships."""

    def __init__(self, config: Config = CONFIG):
        self.config = config

    def build(self, image_id: str, detections: list[Detection]) -> SceneGraph:
        workers = [d for d in detections if d.label == "worker"]
        helmets = [d for d in detections if d.label == "helmet"]
        machinery = [d for d in detections if d.label == "machinery"]

        graph = SceneGraph(image=image_id)
        min_px = self.config.safety.min_helmet_overlap_px

        for i, worker in enumerate(workers, start=1):
            node = {
                "id": f"Worker_{i}",
                "location": [round(c, 2) for c in worker.box],
                "confidence": round(worker.score, 3),
                "wearing_helmet": False,
                "helmet_location": None,
                "evidence": None,          # audit trail: how we decided
            }
            for helmet in helmets:
                # Prefer pixel-mask evidence when SAM masks are available,
                # otherwise fall back to bounding-box IoU.
                if worker.mask is not None and helmet.mask is not None:
                    overlap = _mask_overlap_px(worker.mask, helmet.mask)
                    linked = overlap > min_px
                    evidence = {"method": "mask", "overlap_px": overlap}
                else:
                    iou = _box_iou(worker.box, helmet.box)
                    linked = iou > 0.0
                    evidence = {"method": "box_iou", "iou": round(iou, 3)}

                if linked:
                    node["wearing_helmet"] = True
                    node["helmet_location"] = [round(c, 2) for c in helmet.box]
                    node["evidence"] = evidence
                    break

            graph.workers.append(node)

        graph.machinery = [
            {"id": f"Machine_{j}", "location": [round(c, 2) for c in m.box],
             "confidence": round(m.score, 3)}
            for j, m in enumerate(machinery, start=1)
        ]

        graph.meta = {
            "n_workers": len(workers),
            "n_helmets": len(helmets),
            "n_machinery": len(machinery),
            "used_masks": any(d.mask is not None for d in detections),
        }
        return graph
