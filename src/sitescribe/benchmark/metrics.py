"""Detection metrics: greedy IoU matching -> per-class Precision/Recall/F1.

Standard object-detection scoring at a fixed IoU threshold (0.5 by default, as
claimed on the resume). Predictions are matched greedily to ground-truth boxes
of the same class in descending confidence order; each GT box can be matched at
most once. Unmatched predictions are false positives, unmatched GT are false
negatives.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass


def iou(a, b) -> float:
    x_left, y_top = max(a[0], b[0]), max(a[1], b[1])
    x_right, y_bottom = min(a[2], b[2]), min(a[3], b[3])
    if x_right <= x_left or y_bottom <= y_top:
        return 0.0
    inter = (x_right - x_left) * (y_bottom - y_top)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


@dataclass
class ClassScore:
    label: str
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    def as_row(self) -> dict:
        return {
            "label": self.label, "tp": self.tp, "fp": self.fp, "fn": self.fn,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
        }


class DetectionEvaluator:
    """Accumulates TP/FP/FN across many images, then reports per-class scores.

    `preds`: list of (label, score, box); `gts`: list of (label, box).
    """

    def __init__(self, iou_threshold: float = 0.5):
        self.iou_threshold = iou_threshold
        self._scores: dict[str, ClassScore] = defaultdict(lambda: ClassScore(""))

    def _score(self, label: str) -> ClassScore:
        if self._scores[label].label == "":
            self._scores[label] = ClassScore(label)
        return self._scores[label]

    def add_image(self, preds: list[tuple], gts: list[tuple]) -> None:
        by_class_gt: dict[str, list] = defaultdict(list)
        for label, box in gts:
            by_class_gt[label].append(box)

        by_class_pred: dict[str, list] = defaultdict(list)
        for label, score, box in preds:
            by_class_pred[label].append((score, box))

        labels = set(by_class_gt) | set(by_class_pred)
        for label in labels:
            gt_boxes = by_class_gt.get(label, [])
            matched = [False] * len(gt_boxes)
            preds_sorted = sorted(by_class_pred.get(label, []), key=lambda x: -x[0])
            sc = self._score(label)

            for _, pbox in preds_sorted:
                best_iou, best_j = 0.0, -1
                for j, gbox in enumerate(gt_boxes):
                    if matched[j]:
                        continue
                    v = iou(pbox, gbox)
                    if v > best_iou:
                        best_iou, best_j = v, j
                if best_iou >= self.iou_threshold and best_j >= 0:
                    matched[best_j] = True
                    sc.tp += 1
                else:
                    sc.fp += 1
            sc.fn += matched.count(False)

    def report(self) -> dict:
        rows = [s.as_row() for s in self._scores.values()]
        tp = sum(s.tp for s in self._scores.values())
        fp = sum(s.fp for s in self._scores.values())
        fn = sum(s.fn for s in self._scores.values())
        micro = ClassScore("micro_avg", tp, fp, fn).as_row()
        n = len(rows) or 1
        macro = {
            "label": "macro_avg",
            "precision": round(sum(r["precision"] for r in rows) / n, 4),
            "recall": round(sum(r["recall"] for r in rows) / n, 4),
            "f1": round(sum(r["f1"] for r in rows) / n, 4),
        }
        return {"iou_threshold": self.iou_threshold, "per_class": rows,
                "micro_avg": micro, "macro_avg": macro}
