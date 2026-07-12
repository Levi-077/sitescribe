"""Central configuration for SiteScribe.

Everything tunable — model ids, class prompts, thresholds, safety rules and
API keys — lives here so the pipeline code stays declarative. Secrets are read
from the environment, never hard-coded.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelConfig:
    # Layer 1 — perception model ids (HuggingFace Hub)
    owlvit_id: str = "google/owlvit-base-patch32"          # cascade screener
    dino_id: str = "IDEA-Research/grounding-dino-base"     # cascade verifier
    sam_id: str = "facebook/sam-vit-base"                  # mask extractor


@dataclass(frozen=True)
class DetectionConfig:
    # Open-vocabulary classes SiteScribe looks for. The prompt strings are what
    # get fed to OWL-ViT / Grounding DINO; `name` is the normalised label used
    # everywhere downstream.
    classes: tuple[tuple[str, str], ...] = (
        ("worker", "worker"),
        ("helmet", "helmet"),
        ("machinery", "machinery"),
    )
    # Confidence thresholds.
    screener_threshold: float = 0.20   # OWL-ViT: high recall, deliberately low
    verifier_threshold: float = 0.40   # Grounding DINO: higher precision
    # Cascade escalation: if the cheap screener finds at least this many objects
    # of interest, escalate the image to the expensive DINO+SAM verifier.
    escalate_min_objects: int = 1


@dataclass(frozen=True)
class SafetyRules:
    """Deterministic compliance rules applied in Layer 2/3 (auditable)."""

    require_helmet: bool = True
    # Minimum shared pixels (mask) or IoU>0 (box) to bind a helmet to a worker.
    min_helmet_overlap_px: int = 10


@dataclass(frozen=True)
class ReasoningConfig:
    gemini_model: str = "gemini-2.5-flash"
    local_model: str = "llava"                 # served via Ollama
    # API key is pulled from the environment. Rotate the old committed key!
    gemini_api_key_env: str = "GEMINI_API_KEY"

    @property
    def gemini_api_key(self) -> str | None:
        return os.environ.get(self.gemini_api_key_env)


@dataclass(frozen=True)
class BenchmarkConfig:
    dataset: str = "cppe-5"        # HuggingFace: rishitdagli/cppe-5 / cppe-5
    iou_threshold: float = 0.5     # resume claim: P/R/F1 @ IoU 0.5
    split: str = "test"


@dataclass(frozen=True)
class Config:
    models: ModelConfig = field(default_factory=ModelConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    safety: SafetyRules = field(default_factory=SafetyRules)
    reasoning: ReasoningConfig = field(default_factory=ReasoningConfig)
    benchmark: BenchmarkConfig = field(default_factory=BenchmarkConfig)

    @property
    def class_names(self) -> list[str]:
        return [name for name, _ in self.detection.classes]

    @property
    def text_prompt(self) -> str:
        """Grounding-DINO style prompt: phrases separated by '. '."""
        return ". ".join(prompt for _, prompt in self.detection.classes) + "."


# A ready-to-use default instance.
CONFIG = Config()
