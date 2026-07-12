"""SiteScribe — a tool-augmented LLM reasoning engine for construction-site
safety compliance.

Three-layer pipeline:
    1. Perception   — OWL-ViT ▸ Grounding DINO + SAM detection cascade
    2. Scene graph  — deterministic structured relationships (who wears a helmet)
    3. Reasoning    — auditable compliance report + PAL-style LLM narration
"""
from .config import CONFIG, Config
from .pipeline import PipelineResult, SiteScribe
from .types import Detection, SceneGraph

__all__ = ["SiteScribe", "PipelineResult", "Config", "CONFIG", "Detection", "SceneGraph"]
__version__ = "0.1.0"
