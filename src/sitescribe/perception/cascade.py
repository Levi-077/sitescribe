"""The 2-stage detection cascade (Layer 1 orchestration).

    OWL-ViT screener  --(escalate if it finds anything)-->  DINO + SAM verifier

On large image volumes most frames are empty; the cheap screener rejects those
before we pay for the expensive verifier, cutting overall inference cost while
keeping the high-quality DINO+SAM masks on the frames that matter.
"""
from __future__ import annotations

from dataclasses import dataclass

from PIL import Image

from ..config import CONFIG, Config
from ..types import Detection
from .dino import DinoDetector
from .owlvit import OwlViTScreener
from .sam import SamSegmenter


@dataclass
class CascadeResult:
    detections: list[Detection]
    escalated: bool                 # did we run the expensive verifier?
    screener_hits: int              # how many objects OWL-ViT proposed
    stage: str                      # "screener_only" or "verifier"


class DetectionCascade:
    """Two-stage detector. Set `with_masks=False` to skip SAM for speed."""

    def __init__(self, config: Config = CONFIG, with_masks: bool = True):
        self.config = config
        self.with_masks = with_masks
        self.screener = OwlViTScreener(config)
        self.verifier = DinoDetector(config)
        self.segmenter = SamSegmenter(config) if with_masks else None

    def run(self, image: Image.Image) -> CascadeResult:
        # Stage 1 — cheap screen.
        screened = self.screener.screen(image)
        hits = len(screened)

        if hits < self.config.detection.escalate_min_objects:
            # Nothing interesting; stop here and save the verifier cost.
            return CascadeResult(
                detections=screened, escalated=False, screener_hits=hits, stage="screener_only"
            )

        # Stage 2 — expensive, precise verification.
        verified = self.verifier.detect(image)
        if self.segmenter is not None and verified:
            verified = self.segmenter.segment(image, verified)

        return CascadeResult(
            detections=verified, escalated=True, screener_hits=hits, stage="verifier"
        )
