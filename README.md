# SiteScribe

**Tool-Augmented LLM Reasoning Engine for construction-site safety compliance.**

SiteScribe converts unstructured construction-site images into JSON *scene
graphs* and deterministic, auditable safety-compliance reports. A tool-augmented
LLM reasons over the structured scene graph instead of raw pixels, which makes
its output auditable and hallucination-resistant.

Guided by Prof. Varun Reja (BTP, IIT-B).

## Architecture — a modular 3-layer pipeline

```
image ─▶ Layer 1: Perception        OWL-ViT screener ▸ Grounding DINO + SAM verifier
      ─▶ Layer 2: Scene graph       deterministic worker⇄helmet⇄machine relationships (JSON)
      ─▶ Layer 3: Reasoning         auditable compliance report + PAL-style LLM narration
```

| Layer | Module | Responsibility |
|-------|--------|----------------|
| 1 | `sitescribe.perception` | `OwlViTScreener` → `DinoDetector` + `SamSegmenter`, orchestrated by `DetectionCascade` |
| 2 | `sitescribe.scene_graph` | `SceneGraphBuilder` — mask/box overlap → structured graph with evidence |
| 3 | `sitescribe.reasoning` | `build_report` (deterministic) + `GeminiReasoner` / `LocalReasoner` (narration) |
| — | `sitescribe.benchmark` | CPPE-5 evaluation: per-class Precision/Recall/F1 @ IoU 0.5 |
| — | `sitescribe.viz` | box / mask overlays for inspection |

### The 2-stage detection cascade
OWL-ViT is cheap and high-recall; Grounding DINO + SAM is expensive and precise.
Every image is screened by OWL-ViT first, and only images that contain objects
of interest are escalated to the DINO+SAM verifier — cutting inference cost on
large image volumes while keeping precise masks where they matter.

### Why it doesn't hallucinate
Compliance is decided **in code** (`reasoning/report.py`) from the scene graph,
with each violation citing the worker id and the evidence (mask overlap or box
IoU) that produced it. The LLM only *narrates* this ground truth — it never
invents detections.

## Install

```bash
pip install -r requirements.txt        # or:  pip install -e .
cp .env.example .env                    # add your GEMINI_API_KEY
```

## Usage

Full pipeline on one image (deterministic report only — no API key needed):
```bash
python scripts/run_pipeline.py data/site.jpg
```

With LLM narration + annotated image:
```bash
python scripts/run_pipeline.py data/site.jpg --backend gemini --viz
python scripts/run_pipeline.py data/site.jpg --backend local      # offline LLaVA via Ollama
```

As a library:
```python
from sitescribe import SiteScribe
result = SiteScribe().analyze("data/site.jpg", backend="gemini")
print(result.report.to_dict())      # deterministic verdict
print(result.narrative)             # LLM summary
```

Benchmark on CPPE-5:
```bash
python scripts/run_benchmark.py --limit 50 --out outputs/cppe5_metrics.json
```

## Project layout

```
sitescribe/
├── src/sitescribe/
│   ├── config.py            # models, prompts, thresholds, safety rules
│   ├── types.py             # Detection, SceneGraph
│   ├── pipeline.py          # end-to-end orchestrator (SiteScribe façade)
│   ├── perception/          # Layer 1: owlvit, dino, sam, cascade
│   ├── scene_graph/         # Layer 2: builder
│   ├── reasoning/           # Layer 3: report (deterministic) + llm
│   ├── benchmark/           # metrics + cppe5 runner
│   └── viz/                 # box / mask overlays
├── scripts/                 # run_pipeline.py, run_benchmark.py
├── data/                    # sample site.jpg
└── outputs/                 # generated reports / annotated images (gitignored)
```

## Provenance
Refactored from the original prototype scripts in `../Layer 1/`
(`dino_test.py`, `grounded_sam.py`, `scene_graph.py`, `draw_box.py`,
`llm_query.py`, `local_llm_query.py`), kept there for reference.

> ⚠️ A live Gemini API key was previously hard-coded in `llm_query.py`. **Revoke
> and rotate it**, then set `GEMINI_API_KEY` in your environment instead.
