"""SAM — turns DINO's boxes into pixel-perfect masks.

Refactor of the SAM half of `grounded_sam.py`. Given an image and a list of box
`Detection`s, it fills in each detection's `.mask` with a boolean HxW array.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from ..config import CONFIG, Config
from ..types import Detection


class SamSegmenter:
    """Prompts SAM with DINO boxes to recover per-object masks."""

    def __init__(self, config: Config = CONFIG):
        self.config = config
        self._processor = None
        self._model = None

    def _lazy_load(self):
        if self._model is None:
            from transformers import SamModel, SamProcessor

            model_id = self.config.models.sam_id
            self._processor = SamProcessor.from_pretrained(model_id)
            self._model = SamModel.from_pretrained(model_id)

    def segment(self, image: Image.Image, detections: list[Detection]) -> list[Detection]:
        """Attach a boolean mask to each detection (in place) and return them."""
        import torch

        if not detections:
            return detections
        self._lazy_load()

        image = image.convert("RGB")
        input_boxes = [[d.box for d in detections]]  # one image, N boxes

        inputs = self._processor(image, input_boxes=input_boxes, return_tensors="pt")
        with torch.no_grad():
            outputs = self._model(**inputs)

        masks = self._processor.image_processor.post_process_masks(
            outputs.pred_masks.cpu(),
            inputs["original_sizes"].cpu(),
            inputs["reshaped_input_sizes"].cpu(),
        )[0]

        for det, mask in zip(detections, masks):
            det.mask = self._to_2d_bool(mask)
        return detections

    @staticmethod
    def _to_2d_bool(mask) -> np.ndarray:
        """SAM returns 3 candidate masks per box; collapse to one 2D bool grid."""
        arr = mask.numpy() if hasattr(mask, "numpy") else np.asarray(mask)
        if arr.ndim == 3:
            # [3, H, W] (multi-mask) -> take the first; [H, W, 1] -> squeeze
            arr = arr[0] if arr.shape[0] < 10 else arr[:, :, 0]
        return arr.astype(bool)
