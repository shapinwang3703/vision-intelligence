# Vision Intelligence Pipeline Architecture

> **Single-source architecture reference for the Vision Intelligence layer.**
> Replaces: `pdf_intelligence_engine.md`, `color_intelligence_engine.md`, `vision_confidence_engine.md`,
> `topology_intelligence_engine.md`, `logo_intelligence_engine.md`.
>
> Companion docs: `config/scene_taxonomy.md` (scene details), `bitable_schema_report.md` (schema),
> `vision_system_integration.md`, `learning_log.md`.

---

## Overview

The Vision Intelligence Pipeline is a **7-stage batch processing pipeline** that classifies, extracts, verifies,
and stores structured data from PDFs and images. Every file enters through a single entry point —
`config/pipeline.py:process_file()` — and flows through scene classification, smart routing, domain-specific
extraction, multi-layer verification, a confidence gate, post-write validation, and a learning loop.
Supported inputs: PDF, PNG, JPG, WebP. Supported scenes: invoices (Chinese electronic, circuit/telecom,
VAT special), identity documents, network incidents, brand logos, topology diagrams, and general documents.

---

## Pipeline Stages

```
FILE UPLOAD (PDF / PNG / JPG / WebP)
 │
 ▼
┌──────────────────────────────────────────────────────────────────┐
│ Stage 0: File Ingest + OCR                                       │
│   pdftotext → per-page text     (PDF files)                     │
│   OCR: PaddleOCR / Surya OCR    (image files)                   │
│   → raw_text, structural_features                               │
├──────────────────────────────────────────────────────────────────┤
│ Stage 1: Scene Classifier                                        │
│   config/pipeline.py:SceneClassifier.classify()                 │
│   Scores all 9 Scene enum values via keyword + structural       │
│   signals. Returns SceneResult(scene, confidence, signals).     │
├──────────────────────────────────────────────────────────────────┤
│ Stage 2: Smart Router                                            │
│   config/pipeline.py:SmartRouter.route()                        │
│   Looks up SCENE_REGISTRY → returns extractor + verifier.       │
├──────────────────────────────────────────────────────────────────┤
│ Stage 3: Extraction                                              │
│   Scene-specific extractor runs (pdftotext or LLM).             │
│   Context extractors (e.g., bank_extractor) run in parallel.    │
│   → ExtractResult(extracted, raw_confidence, extractor)         │
├──────────────────────────────────────────────────────────────────┤
│ Stage 4: Verification (4 layers)                                 │
│   L1 Structural → L2 Rules → L3 Confidence → L4 Semantic       │
│   validators/invoice_verifier.py, validators/semantic_validator.py│
│   → VerifyResult(passed, confidence, issues, level)             │
├──────────────────────────────────────────────────────────────────┤
│ Stage 5: Confidence Gate (5 rules)                               │
│   validators/confidence_gate.py                                 │
│   G1 OCR Silence | G2 OCR Divergence | G3 Color Ambiguity       │
│   G4 Low Consensus | G5 Text-Color Mismatch                     │
│   → GateResult(AUTO_WRITE / FLAGGED / BLOCKED)                  │
├──────────────────────────────────────────────────────────────────┤
│ Stage 6: Write                                                   │
│   AUTO_WRITE → Feishu Bitable (structured)                      │
│   FLAGGED → write + mark risk factors                           │
│   BLOCKED → return failure with reason trace                    │
├──────────────────────────────────────────────────────────────────┤
│ Stage 7: Post-Write Verify + Learn                              │
│   storage/post_write_verifier.py: readback sample N records     │
│   Learning loop: log to /tmp/hermes_extract/pipeline_runs.jsonl │
│   Per-scene accuracy stats updated in-memory                    │
└──────────────────────────────────────────────────────────────────┘
```

---

## Scene Registry

All 9 supported scenes with their detection signals and routing (defined in `config/pipeline.py`).

| # | Scene ID | Enum | Detection Signals | Extractor | Verifier |
|---|----------|------|-------------------|-----------|----------|
| 1 | `chinese_invoice` | `CHINESE_INVOICE` | 发票 + 发票号码 + 价税合计／购买方／销售方 | `scene_chinese_invoice_extractor:extract_chinese_invoice` | `invoice_verifier:verify` |
| 2 | `circuit_invoice` | `CIRCUIT_INVOICE` | "Invoice" + Circuit ID + Charge Type + PCCW/Console Connect | `scene_circuit_invoice_extractor:extract_circuit_invoices` | `invoice_verifier:verify` |
| 3 | `vat_invoice` | `VAT_INVOICE` | 增值税专用发票 + 校验码 + 不含税金额／税额 | `extractors.vat_invoice:extract_vat_invoice` | `validators.invoice_verifier:verify` |
| 4 | `identity_document` | `IDENTITY_DOCUMENT` | 身份证号 pattern／营业执照／护照 | `extractors.identity_document:extract_identity_doc` | `validators.semantic_validator:validate` |
| 5 | `network_incident` | `NETWORK_INCIDENT` | 运维事件／故障／error-down／RFO | `pdf_intelligence:extract_text` | `semantic_validator:validate` |
| 6 | `brand_logo` | `BRAND_LOGO` | text_density=low, dominant_color >60%, word_count <10 | `color_pipeline:match_brand` | `semantic_validator:validate` |
| 7 | `topology_diagram` | `TOPOLOGY_DIAGRAM` | node_count ≥3, connector_lines=high | `topology_detector_v5:TopologyDetectorV5` | `semantic_validator:validate` |
| 8 | `general_document` | `GENERAL_DOCUMENT` | catch-all: text_density=medium-high, nothing else triggered | `pdf_intelligence:extract_text` | `judge_engine:JudgeEngine` |
| 9 | `unknown` | `UNKNOWN` | fallback when no scene scores ≥ 0.15 | `pdf_intelligence:extract_text` | `judge_engine:JudgeEngine` |

Context extractors (run alongside main extractor for invoices):
- `extractors/bank_extractor.py:extract_banks_from_pdf` — extracts beneficiary, SWIFT, account, currency.

---

## Extractors

| Extractor | File | Scenes | Input | Output |
|-----------|------|--------|-------|--------|
| Chinese Invoice | `extractors/chinese_invoice.py` | chinese_invoice | PDF bytes | `[{invoice_no, buyer, seller, line_items, total_amount, grand_total}]` |
| Circuit Invoice | `extractors/circuit_invoice.py` | circuit_invoice | PDF bytes | `[{invoice_no, circuit_id, line_items, total_due, currency}]` |
| VAT Invoice | `extractors/vat_invoice.py` | vat_invoice | PDF bytes | `[{invoice_no, verification_code, pre_tax_amount, tax_amount, total}]` |
| Identity Document | `extractors/identity_document.py` | identity_document | PDF bytes | `[{doc_type, redacted_fields, ...}]` |
| Bank (context) | `extractors/bank_extractor.py` | chinese_invoice, circuit_invoice, vat_invoice | per-page text list | `[{beneficiary, swift, account, currency}]` |
| Scene Chinese Invoice | `scene_chinese_invoice_extractor.py` | chinese_invoice | file path | `[{invoice_no, buyer, seller, line_items, ...}]` |
| Scene Circuit Invoice | `scene_circuit_invoice_extractor.py` | circuit_invoice | file path | `[{invoice_no, line_items, ...}]` |
| Color Pipeline | `vision/color_pipeline.py` | brand_logo | image | `[{palette, primary_colors, detected_type}]` |
| Topology Detector V5 | `vision/topology_detector.py` | topology_diagram | image | `{nodes, links, primitives, regions}` |
| PDF Intelligence | `vision/pdf_intelligence.py` | general_document, unknown | PDF bytes | `{headings, tables, entities, summary}` |

---

## Verification Layers

The pipeline applies **4 verification layers** before any data is written:

### L1 — Structural Integrity (`validators/invoice_verifier.py`)
- Checks required fields present (invoice_no, date, parties)
- Validates field types (dates parseable, amounts numeric)
- Verifies line items have complete columns

### L2 — Rule Conflict Detection (`validators/invoice_verifier.py`)
- Sum of line items vs grand total (±0.02 tolerance)
- Tax = amount × tax_rate check
- Date sanity (invoice_date ≤ due_date, not future)

### L3 — Confidence Scoring (`validators/confidence_gate.py`)
- OCR confidence thresholds per engine
- Structural confidence (layout, reading order, table structure)
- Color extraction confidence (silhouette score)

### L4 — Semantic Consistency (`validators/semantic_validator.py`)
- **Layer A — Role Attribution**: payer ≠ payee, beneficiary matches provider
- **Layer B — Context Coherence**: invoice currency in bank currencies, node labels consistent
- **Layer C — Domain Reasonableness**: tax rates by industry, port speed sanity, color norms

---

## Gate Thresholds

Per-scene confidence thresholds for AUTO_WRITE / FLAGGED / BLOCKED decisions (`config/pipeline.py:SCENE_THRESHOLDS`).

| Scene | AUTO_WRITE (≥) | FLAGGED (≥) | BLOCKED (<) | Rationale |
|-------|----------------|-------------|-------------|-----------|
| chinese_invoice | 0.95 | 0.80 | 0.80 | Strict — financial data, money amounts |
| circuit_invoice | 0.95 | 0.80 | 0.80 | Strict — financial data |
| vat_invoice | 0.95 | 0.80 | 0.80 | Strict — tax/financial data |
| identity_document | 0.90 | 0.75 | 0.75 | High — PII data with redaction |
| network_incident | 0.85 | 0.65 | 0.65 | Medium — operational data |
| brand_logo | 0.75 | 0.55 | 0.55 | Relaxed — visual recognition, low stakes |
| topology_diagram | 0.80 | 0.60 | 0.60 | Medium — structural extraction |
| general_document | 0.85 | 0.55 | 0.55 | Catch-all — quality varies |
| unknown | 0.85 | 0.60 | 0.60 | Fallback default |

### Gate Rules (5-rule engine in `validators/confidence_gate.py`)

| Rule | Condition | Action | Discount |
|------|-----------|--------|----------|
| G1 OCR Silence | All engines text_count = 0 | **BLOCK** | — |
| G2 OCR Divergence | std > mean × 0.8 | FLAG | ×0.70 |
| G3 Color Ambiguity | max color ratio > 80% or ≤2 clusters | FLAG | ×0.75 |
| G4 Low Consensus | All engines conf < 0.3 | **BLOCK** | — |
| G5 Text-Color Mismatch | Has text but only gray/white/black | FLAG | ×0.85 |

---

## Data Flow

```
Input (PDF / image)
    │
    ├── Temporary files: /tmp/hermes_extract/ (pdftotext output, intermediate OCR)
    │
    ▼
Recognition Pipeline (config/pipeline.py:process_file())
    │
    ├── Structured output → Feishu Bitable
    │   - Invoices → Invoice Records table
    │   - Identity docs → Identity Records table (with PII redaction)
    │   - Bank info → Bank Info table
    │   - Incidents → Incident Records table
    │   - Logos → Brand Assets table
    │   - Topologies → Topology tables
    │
    ├── Run log (JSONL): /tmp/hermes_extract/pipeline_runs.jsonl
    │
    └── Memory Layer (future): color.ssot.{brand_id}, topology.*, vision.confidence.*
```

**Post-write verification** (`storage/post_write_verifier.py`): samples N records from Bitable,
reads back, field-level compares. Actions: NONE / FIELD_FIX / RECORD_ROLLBACK / BATCH_ROLLBACK.

---

## Extension Guide: Adding a New Scene

Follow these 5 steps to add a new document scene to the pipeline:

### 1. Add Scene Enum Value
In `config/pipeline.py`, add to the `Scene(str, Enum)` class:
```python
class Scene(str, Enum):
    ...
    MY_NEW_SCENE = "my_new_scene"
```

### 2. Add Detection Signals
Add to `SCENE_SIGNALS` dict in `config/pipeline.py`:
```python
SCENE_SIGNALS[Scene.MY_NEW_SCENE] = {
    "keywords_required": ["must_have_keyword"],
    "keywords_strong": ["strong_indicator"],
    "keywords_support": ["bonus_keyword"],
    "structural": {"text_density": "medium", ...},
    "confidence_weights": {
        "keywords_required": 0.40, "keywords_strong": 0.35,
        "keywords_support": 0.15, "structural": 0.10,
    },
}
```

### 3. Add to SCENE_REGISTRY
Map the scene to an extractor and verifier in `config/pipeline.py`:
```python
SCENE_REGISTRY[Scene.MY_NEW_SCENE] = {
    "extractor": {"module": "extractors.my_scene", "function": "extract_my_scene"},
    "verifier": {"module": "validators.semantic_validator", "function": "validate"},
}
```

### 4. Create Extractor
Create `extractors/my_scene.py` with a function that accepts file bytes/path and returns a
list of extracted dicts:
```python
def extract_my_scene(file_path: str) -> list[dict]:
    """Extract structured data from a MY_NEW_SCENE file."""
    text = run_pdftotext(file_path)
    # ... parse, extract fields ...
    return [{"field1": value, "field2": value}]
```

### 5. Update Scene Taxonomy
Add a new section to `config/scene_taxonomy.md` documenting:
- Description, detection signals, extraction key fields
- Verification method and gate thresholds
- Known pitfalls

### Optional: Add Verifier Rules
If the scene needs domain-specific verification beyond generic semantic validation, add a new
method in `validators/semantic_validator.py` or create a dedicated verifier and reference it
in the registry.

---

## Dependencies

### Python Packages (from `requirements.txt` / installed)
| Package | Version | Purpose |
|---------|---------|---------|
| `opencv-python-headless` | 4.11+ | Image preprocessing, K-Means, contour detection |
| `PyMuPDF` | 1.27.2 | PDF page extraction, metadata, text extraction |
| `marker-pdf` | 1.10.2 | PDF → Markdown conversion (primary engine) |
| `surya-ocr` | 0.17.1 | English/multilingual OCR engine |
| `PaddleOCR` | 3.6.0 | Chinese/table/structure OCR engine |
| `Pillow` | latest | Image format handling, rasterization |
| `numpy` | latest | Numerical arrays, image operations |

### System Requirements
| Tool | Purpose | Install |
|------|---------|---------|
| `pdftotext` | PDF text extraction (poppler-utils) | `apt install poppler-utils` |
| `tesseract` | Fallback OCR engine | `apt install tesseract-ocr` |
| `tesseract-chi-sim` | Chinese OCR data | `apt install tesseract-ocr-chi-sim` |

### Local Storage
| Path | Purpose | TTL |
|------|---------|-----|
| `/tmp/hermes_extract/` | Temporary pipeline artifacts (pdftotext output, intermediate JSON) | 24h |
| `/tmp/hermes_extract/pipeline_runs.jsonl` | Run history log (all stages, all scenes) | 90 days |

---

*Architecture version: 1.0.0 — replaces all 6 per-engine design docs. Last updated: 2026-06-07.*