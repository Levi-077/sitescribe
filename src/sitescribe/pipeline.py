"""SiteScribe end-to-end pipeline — wires the three layers together.

    image ─▶ Layer 1: DetectionCascade (OWL-ViT ▸ DINO+SAM)
          ─▶ Layer 2: SceneGraphBuilder            (JSON scene graph)
          ─▶ Layer 3: deterministic report + LLM narration

This is the single entry point that replaces the old manual copy-paste flow
between the standalone scripts.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Optional

from PIL import Image

from .config import CONFIG, Config
from .perception.cascade import CascadeResult, DetectionCascade
from .reasoning.llm import get_reasoner
from .reasoning.report import ComplianceReport, build_report
from .scene_graph.builder import SceneGraphBuilder
from .types import SceneGraph


@dataclass
class PipelineResult:
    image: str
    scene_graph: SceneGraph
    report: ComplianceReport
    cascade: CascadeResult
    narrative: Optional[str] = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "image": self.image,
            "scene_graph": self.scene_graph.to_dict(),
            "compliance_report": self.report.to_dict(),
            "cascade": {
                "stage": self.cascade.stage,
                "escalated": self.cascade.escalated,
                "screener_hits": self.cascade.screener_hits,
            },
            "narrative": self.narrative,
            "meta": self.meta,
        }


class SiteScribe:
    """High-level façade over the full pipeline."""

    def __init__(self, config: Config = CONFIG, with_masks: bool = True):
        self.config = config
        self.cascade = DetectionCascade(config, with_masks=with_masks)
        self.builder = SceneGraphBuilder(config)

    def analyze(
        self,
        image_path: str,
        user_query: str = "Give me a safety summary of the site. "
                          "How many workers and machines are there, and are there "
                          "any safety violations I need to worry about?",
        backend: Optional[str] = None,   # "gemini" | "local" | None (skip LLM)
    ) -> PipelineResult:
        image = Image.open(image_path)
        image_id = os.path.basename(image_path)

        # Layer 1 — perception cascade.
        cascade = self.cascade.run(image)

        # Layer 2 — structured scene graph.
        graph = self.builder.build(image_id, cascade.detections)

        # Layer 3a — deterministic, auditable compliance verdict.
        report = build_report(graph, self.config)

        # Layer 3b — optional natural-language narration over the ground truth.
        narrative = None
        if backend:
            narrative = get_reasoner(backend, self.config).summarise(graph, report, user_query)

        return PipelineResult(
            image=image_id, scene_graph=graph, report=report,
            cascade=cascade, narrative=narrative,
            meta={"detector_stage": cascade.stage, "n_detections": len(cascade.detections)},
        )
