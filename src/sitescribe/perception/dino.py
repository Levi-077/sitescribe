"""Grounding DINO — the open-vocabulary bounding-box detector.

Refactor of the original `dino_test.py` / DINO half of `grounded_sam.py` into a
reusable class. Loads the model once and exposes `detect()`.
"""
from __future__ import annotations

from PIL import Image

from ..config import CONFIG, Config
from ..types import Detection


class DinoDetector:
    """Zero-shot box detector used as the precision *verifier* in the cascade."""

    def __init__(self, config: Config = CONFIG):
        self.config = config
        self._processor = None
        self._model = None

    def _lazy_load(self):
        # Imported lazily so `import sitescribe` doesn't pull in torch until a
        # model is actually needed (keeps the benchmark/CLI help fast).
        if self._model is None:
            import torch  # noqa: F401
            from transformers import (
                AutoModelForZeroShotObjectDetection,
                AutoProcessor,
            )

            model_id = self.config.models.dino_id
            self._processor = AutoProcessor.from_pretrained(model_id)
            self._model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id)

    def detect(self, image: Image.Image, threshold: float | None = None) -> list[Detection]:
        import torch

        self._lazy_load()
        threshold = threshold if threshold is not None else self.config.detection.verifier_threshold

        inputs = self._processor(
            images=image, text=self.config.text_prompt, return_tensors="pt"
        )
        with torch.no_grad():
            outputs = self._model(**inputs)

        results = self._processor.image_processor.post_process_object_detection(
            outputs, target_sizes=[image.size[::-1]], threshold=threshold
        )[0]

        detections: list[Detection] = []
        for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
            detections.append(
                Detection(
                    label=self._normalise_label(label),
                    score=float(score.item()),
                    box=[float(c) for c in box.tolist()],
                    source="dino",
                )
            )
        return detections

    def _normalise_label(self, label) -> str:
        """Map DINO's raw label back to a configured class name.

        Grounding DINO may return a phrase (string) or an index depending on the
        transformers version; handle both and fall back to the raw value.
        """
        names = self.config.class_names
        if isinstance(label, str):
            low = label.lower().strip(" .")
            for name in names:
                if name in low or low in name:
                    return name
            return low or "unknown"
        try:
            idx = int(label)
            return names[idx] if 0 <= idx < len(names) else "unknown"
        except (ValueError, TypeError):
            return "unknown"
