# SiteScribe — Roadmap

Task breakdown to fully deliver every claim in the résumé. Each task lists the
résumé claim it backs and its acceptance criteria. Status legend:
✅ done · 🟡 scaffolded (code exists, needs real-model validation) · ⬜ not started.

| # | Task | Backs résumé claim | Status |
|---|------|--------------------|--------|
| 0 | Package restructure (`src/` layout, 3 layers, config, CLI, README) | 3-layer pipeline | ✅ |
| 1 | Environment & model setup (venv, torch/transformers/datasets, verify weight downloads) | all | ⬜ |
| 2 | Layer 1 validation — run OWL-ViT + Grounding DINO + SAM on `data/site.jpg`; tune thresholds | zero-shot DINO+SAM perception | 🟡 |
| 3 | 2-stage cascade evaluation — measure OWL-ViT-screen vs full-verify cost on an image batch; log escalation stats | OWL-ViT→DINO+SAM cascade, cost reduction | 🟡 |
| 4 | CPPE-5 benchmark run — produce per-class P/R/F1 @ IoU 0.5 table; save to `outputs/` and README | benchmarked P/R/F1 on CPPE-5 @ IoU 0.5 | 🟡 |
| 5 | Scene graph validation — verify Layer 2 mask-overlap path on real detections | JSON scene graphs | 🟡 |
| 6 | PAL reasoning end-to-end — wire real Gemini 2.5 Flash + LLaVA; confirm narration never exceeds the deterministic report (hallucination test) | tool-augmented LLMs via PAL | 🟡 |
| 7 | Auditability — JSON export of scene graph + evidence trail; commit a sample report artifact | deterministic, auditable reports | 🟡 |
| 8 | Literature survey doc (`docs/survey.md`) — architecture / evaluation / gaps per paper | surveyed LLM+CV construction-safety literature | ⬜ |
| 9 | Tests + CI — unit tests for pure-logic layers; GitHub Actions workflow | engineering quality | ⬜ |
| 10 | Docs & polish — README results section, example outputs, LICENSE | presentation | ⬜ |

## Detail

### 1. Environment & model setup
`python -m venv .venv`; `pip install -r requirements.txt`. Confirm OWL-ViT,
Grounding DINO, and SAM checkpoints download and load. **Done when** all three
models load in a smoke script on the target machine.

### 2. Layer 1 validation
Run each detector on `data/site.jpg`; inspect boxes/masks via `viz`. Tune
`screener_threshold` / `verifier_threshold` in `config.py`. **Done when**
workers/helmets/machinery are detected with sensible confidence.

### 3. 2-stage cascade evaluation
Run `DetectionCascade` over a batch (mix of populated + empty frames). Record
how many frames the OWL-ViT screener rejects and the wall-clock/compute saved
vs always running DINO+SAM. **Done when** a cost-savings number is documented.

### 4. CPPE-5 benchmark
`python scripts/run_benchmark.py --out outputs/cppe5_metrics.json`. **Done when**
a per-class P/R/F1 @ IoU 0.5 table is committed and referenced in the README.

### 5. Scene graph validation
Feed real SAM masks into `SceneGraphBuilder`; confirm worker⇄helmet binding via
pixel overlap. **Done when** the mask path produces correct `wearing_helmet`.

### 6. PAL reasoning end-to-end
Set `GEMINI_API_KEY`; run `run_pipeline.py --backend gemini` and `--backend
local`. Add a test that the narrative reports exactly the violations in the
deterministic report (no invented objects). **Done when** the hallucination test
passes for both backends.

### 7. Auditability
Ensure every result serialises to JSON with the evidence trail. Commit an
example `outputs/site_report.json`. **Done when** a reviewer can trace each
violation to its evidence.

### 8. Literature survey
`docs/survey.md`: for each LLM+CV construction-safety paper — architecture,
evaluation, unresolved gaps. **Done when** ≥5 papers are dissected.

### 9. Tests + CI
`pytest` for `scene_graph`, `report`, `benchmark.metrics` (already smoke-tested);
`.github/workflows/ci.yml` running them on push. **Done when** CI is green.

### 10. Docs & polish
README results section with the CPPE-5 table + a sample annotated image; add a
LICENSE. **Done when** the repo reads as portfolio-ready.
