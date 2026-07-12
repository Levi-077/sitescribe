"""OWL-ViT — the cheap, high-recall screener (stage 1 of the cascade).

OWL-ViT is fast and cheap relative to Grounding DINO + SAM. We run it first on
every image with a deliberately low threshold to catch *anything* that might be
a worker / helmet / machine. Only images it flags get escalated to the
expensive verifier — this is the cost-reduction mechanism claimed on the resume.
"""
from __future__ import annotations

from PIL import Image

from ..config import CONFIG, Config
from ..types import Detection


class OwlViTScreener:
    """Fast open-vocabulary screener. High recall, modest precision."""

    def __init__(self, config: Config = CONFIG):
        self.config = config
        self._processor = None
        self._model = None

    def _lazy_load(self):
        if self._model is None:
            from transformers import OwlViTForObjectDetection, OwlViTProcessor

            model_id = self.config.models.owlvit_id
            self._processor = OwlViTProcessor.from_pretrained(model_id)
            self._model = OwlViTForObjectDetection.from_pretrained(model_id)

    def screen(self, image: Image.Image, threshold: float | None = None) -> list[Detection]:
        import torch

        self._lazy_load()
        threshold = threshold if threshold is not None else self.config.detection.screener_threshold

        # OWL-ViT takes a list of text queries (per class), not a single prompt.
        queries = self.config.class_names
        inputs = self._processor(text=[queries], images=image, return_tensors="pt")
        with torch.no_grad():
            outputs = self._model(**inputs)

        target_sizes = torch.tensor([image.size[::-1]])
        results = self._processor.post_process_object_detection(
            outputs=outputs, target_sizes=target_sizes, threshold=threshold
        )[0]

        detections: list[Detection] = []
        for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
            detections.append(
                Detection(
                    label=queries[int(label)],
                    score=float(score.item()),
                    box=[float(c) for c in box.tolist()],
                    source="owlvit",
                )
            )
        return detections
