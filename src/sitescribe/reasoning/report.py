"""Deterministic, auditable compliance report (Layer 3, no LLM).

This is the "deterministic, auditable safety compliance report" from the resume.
It applies the configured safety rules to the scene graph *in code*, so the
verdict is reproducible and every violation cites the worker id and evidence
that produced it. The LLM layer only ever *narrates* this ground truth — it
never invents it, which is what eliminates detection hallucination.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
from typing import Any

from ..config import CONFIG, Config
from ..types import SceneGraph


@dataclass
class Violation:
    worker_id: str
    rule: str
    detail: str
    location: list[float]


@dataclass
class ComplianceReport:
    image: str
    n_workers: int
    n_machinery: int
    n_compliant: int
    violations: list[Violation] = field(default_factory=list)

    @property
    def is_compliant(self) -> bool:
        return not self.violations

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["is_compliant"] = self.is_compliant
        return d


def build_report(graph: SceneGraph, config: Config = CONFIG) -> ComplianceReport:
    violations: list[Violation] = []

    if config.safety.require_helmet:
        for w in graph.workers:
            if not w.get("wearing_helmet"):
                violations.append(
                    Violation(
                        worker_id=w["id"],
                        rule="require_helmet",
                        detail="Worker detected without a helmet.",
                        location=w["location"],
                    )
                )

    n_workers = len(graph.workers)
    return ComplianceReport(
        image=graph.image,
        n_workers=n_workers,
        n_machinery=len(graph.machinery),
        n_compliant=n_workers - len(violations),
        violations=violations,
    )
