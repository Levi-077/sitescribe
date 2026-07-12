"""Shared data structures passed between the three pipeline layers.

Keeping these in one place means Layer 1 (perception), Layer 2 (scene graph)
and Layer 3 (reasoning) all agree on the exact shape of the data flowing
between them, and the whole thing stays JSON-serialisable for auditability.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Optional

import numpy as np

# A bounding box in absolute pixel coordinates: [x1, y1, x2, y2].
Box = list[float]


@dataclass
class Detection:
    """A single detected object coming out of the perception layer."""

    label: str                      # normalised class name, e.g. "worker"
    score: float                    # detector confidence in [0, 1]
    box: Box                        # [x1, y1, x2, y2] absolute pixels
    source: str = "dino"            # which detector produced it (owlvit/dino/sam)
    mask: Optional[np.ndarray] = field(default=None, repr=False)  # HxW bool, optional

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe view (drops the raw mask array; keeps its pixel area)."""
        d = {
            "label": self.label,
            "score": round(float(self.score), 4),
            "box": [round(float(c), 2) for c in self.box],
            "source": self.source,
        }
        if self.mask is not None:
            d["mask_area_px"] = int(np.count_nonzero(self.mask))
        return d


@dataclass
class SceneGraph:
    """Structured, JSON-serialisable description of one image.

    This is the hand-off artefact between Layer 2 and Layer 3. The LLM in
    Layer 3 reasons over *this* rather than raw pixels, which is what makes
    the reasoning auditable and hallucination-resistant.
    """

    image: str                                  # source image path/id
    workers: list[dict[str, Any]] = field(default_factory=list)
    machinery: list[dict[str, Any]] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
