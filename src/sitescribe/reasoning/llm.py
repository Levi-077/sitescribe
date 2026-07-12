"""Tool-augmented LLM reasoners (Layer 3).

Both back-ends follow the same PAL-style contract: the deterministic
`ComplianceReport` (computed in code) and the JSON scene graph are handed to the
LLM as *ground truth*, and the model's only job is to turn them into a clear,
professional natural-language safety summary. It reasons over structure, never
over raw pixels — so it cannot hallucinate a detection.
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod

from ..config import CONFIG, Config
from ..types import SceneGraph
from .report import ComplianceReport


def build_prompt(graph: SceneGraph, report: ComplianceReport, user_query: str) -> str:
    return f"""You are SiteScribe, an intelligent construction-site safety assistant.

You are given (1) a structured JSON scene graph of the objects detected on site
and (2) a deterministic compliance report already computed from it. Treat BOTH
as ground truth. Do NOT invent objects, workers, or violations that are not
present in this data.

SCENE GRAPH:
{json.dumps(graph.to_dict(), indent=2)}

DETERMINISTIC COMPLIANCE REPORT (authoritative):
{json.dumps(report.to_dict(), indent=2)}

USER QUERY:
{user_query}

INSTRUCTIONS:
1. Answer the query in a clear, professional, easily readable format.
2. Report worker and machinery counts from the data.
3. For every entry in `violations`, flag it explicitly and cite the worker id.
4. State the overall compliance status. Add nothing not supported by the data.
"""


class Reasoner(ABC):
    def __init__(self, config: Config = CONFIG):
        self.config = config

    @abstractmethod
    def _complete(self, prompt: str) -> str: ...

    def summarise(self, graph: SceneGraph, report: ComplianceReport, user_query: str) -> str:
        return self._complete(build_prompt(graph, report, user_query))


class GeminiReasoner(Reasoner):
    """Cloud back-end (Gemini 2.5 Flash) via the google-genai client."""

    def _complete(self, prompt: str) -> str:
        from google import genai

        api_key = self.config.reasoning.gemini_api_key
        if not api_key:
            raise RuntimeError(
                f"Set the {self.config.reasoning.gemini_api_key_env} environment "
                "variable with your Gemini API key."
            )
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=self.config.reasoning.gemini_model, contents=prompt
        )
        return response.text


class LocalReasoner(Reasoner):
    """Fully-offline back-end (LLaVA served by Ollama)."""

    def _complete(self, prompt: str) -> str:
        import ollama

        response = ollama.chat(
            model=self.config.reasoning.local_model,
            messages=[{"role": "user", "content": prompt}],
        )
        return response["message"]["content"]


def get_reasoner(backend: str = "gemini", config: Config = CONFIG) -> Reasoner:
    backend = backend.lower()
    if backend == "gemini":
        return GeminiReasoner(config)
    if backend in ("local", "llava", "ollama"):
        return LocalReasoner(config)
    raise ValueError(f"Unknown reasoning backend: {backend!r}")
