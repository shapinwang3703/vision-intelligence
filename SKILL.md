---
name: vision-intelligence
description: "⚠️ AUTO-LOAD on ANY image/PDF/扫描件. 9-scene auto-classify→extract→verify→gate→learn pipeline. 中国电子发票/国际专线发票/增值税专票/Brand Logo/网络拓扑/身份证件. NEVER hallucinate brands or colors — Gate blocks LLM before SSOT write."
version: 3.0.0
author: Tianfeng AI
license: MIT
platforms: [linux]
metadata:
  hermes:
    tags: [vision, invoice, ocr, logo, topology, extraction, pdf, bitable, feishu]
    homepage: https://github.com/nousresearch-hermes/vision-intelligence
    related_skills: [ocr-and-documents, hermes-agent-skill-authoring]
---

# Vision Intelligence Pipeline

> **🔴 TRIGGERS — Load this skill when:**
> - User uploads ANY image (.jpg/.png/.webp/.bmp)
> - User uploads ANY PDF or scan
> - User says "分析这张图片" / "识别这个文件" / "提取发票" / "这是什么品牌"
> - User mentions invoice/logo/topology/document/circuit/身份证/营业执照
> - User references 飞书多维表格 / bitable
> - Any visual content enters the conversation

**One pipeline for everything. Upload → Pipeline auto-decides what to do.**

## Overview

Vision Intelligence Pipeline is a **self-contained** 9-scene recognition system that handles every kind of visual input thrown at it:

1. **Classify** — SceneClassifier auto-detects: Chinese e-invoice, International circuit invoice, VAT invoice, Brand logo, Network topology, Identity document, Network incident, General document
2. **Route** — SmartRouter dispatches to the correct extractor+verifier pair
3. **Extract** — Structured fields from PDFs, images, scans (OCR→structured→validated)
4. **Verify** — 4-layer validation (L1 structural, L2 rule conflict, L3 confidence, L4 semantic)
5. **Gate** — 5-rule visual Gate (Color SSOT, Text-Color mismatch, OCR divergence) blocks LLM hallucinations before data lands in storage
6. **Write** — Auto-write to Feishu Bitable (with 3x exponential backoff retry)
7. **Re-verify** — PostWriteVerifier reads back random samples, field-by-field comparison, 3-level rollback
8. **Learn** — Every run logged to JSONL, auto-generates learning_log.md

**Core principle: Store nothing without verification. Trust nothing from LLM vision without Gate.**

## When to Use

- Receiving any image or PDF in chat → process it
- "帮我分析这张发票" → classify + extract + write to Bitable
- "这个logo是什么颜色" → color_pipeline + Gate (NEVER guess)
- "这个拓扑图有多少节点" → topology_detector (OpenCV, not LLM)
- "身份证脱敏后存起来" → identity_document extractor with auto-redaction
- Building structured datasets from documents → full pipeline → Bitable

**Do NOT use for:** casual photo viewing, memes, text-only conversations (no visual input).

## Installation (one-time)

```bash
# 1. Install skill
hermes skills install https://raw.githubusercontent.com/nousresearch-hermes/vision-intelligence/main/SKILL.md

# 2. Install dependencies (only once)
pip install paddlepaddle==3.1.1 paddleocr==3.6.0 opencv-python-headless==4.11.0 \
            numpy>=1.26 scikit-learn>=1.5

# 3. Verify OCR engine
python -c "from paddleocr import PaddleOCR; PaddleOCR(lang='ch').predict('/tmp/test.png')"

# 4. Set Feishu credentials
hermes config set feishu.bitable_app_token "JLaGbJaW6aaj91s1PDecpYzenmf"
```

## Architecture

```
File (PDF / Image / Scan)
  │
  ├─ Stage 0: SceneClassifier ─── chinese_invoice? circuit_invoice? brand_logo? ...
  │
  ├─ Stage 1: SmartRouter ──────── dispatch to extractor+verifier pair
  │
  ├─ Stage 2: Extract ──────────── OCR → structured fields (invoice number, amounts, circuits...)
  │     ├─ extractors/chinese_invoice.py      — 电子发票
  │     ├─ extractors/circuit_invoice.py      — PCCW/Console Connect
  │     ├─ extractors/vat_invoice.py          — 增值税专用发票
  │     ├─ extractors/identity_document.py    — ID documents + redaction
  │     └─ extractors/bank_extractor.py       — Bank account extraction
  │
  ├─ Stage 3: Verify ───────────── 4-layer validation
  │     ├─ L1: invoice_verifier.py            — structural integrity
  │     ├─ L2: invoice_verifier.py            — rule conflicts
  │     ├─ L3: invoice_verifier.py            — confidence scoring
  │     ├─ L4: semantic_validator.py          — semantic consistency
  │     └─ classification_verifier.py         — reverse-classification check
  │
  ├─ Stage 4: Gate ─────────────── confidence_gate.py (5 rules)
  │     ├─ G1: OCR Silence
  │     ├─ G2: OCR Divergence
  │     ├─ G3: Color Ambiguity
  │     ├─ G4: Low Consensus
  │     └─ G5: Text-Color Mismatch
  │     Output: AUTO_WRITE / FLAGGED / BLOCKED
  │
  ├─ Stage 5: Write ─────────────── Feishu Bitable (3x exponential backoff)
  │
  ├─ Stage 6: PostWriteVerify ───── read-back random samples, field-by-field compare
  │     └─ 3-level rollback: field → record → batch
  │
  └─ Stage 7: Learn ─────────────── JSONL log → learning/generate.py → learning_log.md
```

## Directory Layout

```
config/
  pipeline.py              ← SINGLE ENTRY POINT: RecognitionPipeline class
  scene_taxonomy.md        ← 9-scene dictionary (signals, thresholds, traps)
extractors/
  chinese_invoice.py       ← 电子发票 extractor (发票号码+价税合计+销售方/购买方)
  circuit_invoice.py       ← 国际专线发票 extractor (Circuit ID+Charge Type+Bank)
  vat_invoice.py           ← 增值税专票 extractor (专票特有字段)
  identity_document.py     ← 证件 extractor (姓名/证件号+PII脱敏)
  bank_extractor.py        ← 银行信息提取 (账户名+SWIFT+账号+币种)
validators/
  invoice_verifier.py      ← L1/L2/L3 验证引擎 (verify+get_confidence)
  semantic_validator.py    ← L4 语义检查 (角色归属/上下文一致性/行业合理性)
  confidence_gate.py       ← 5规则 Gate (pass/flag/block)
  classification_verifier.py ← 反向分类自验证
  judge_engine.py          ← 通用 Judge 框架
vision/
  color_pipeline.py        ← Brand SSOT + 行业语境匹配 (NEVER GUESS)
  topology_detector.py     ← 10图元 OpenCV 检测
  pdf_intelligence.py      ← PDF 预处理 (pdftotext+meta)
storage/
  post_write_verifier.py   ← 写入后读回验证+三级回滚
learning/
  generate.py              ← 自动生成 learning_log.md
utils.py                   ← run_pdftotext() 共享工具
```

## Quick Start

```python
from config.pipeline import RecognitionPipeline

# One-line processing
pipeline = RecognitionPipeline()
result = pipeline.process_file("/path/to/invoice.pdf")

print(f"Scene: {result.scene}")
print(f"Gate:  {result.gate}")
print(f"Data:  {result.data}")
```

## Scene Taxonomy

| Scene | Trigger Signals | Extractor | Gate Threshold |
|-------|----------------|-----------|---------------|
| `chinese_invoice` | 发票号码 + 价税合计 + 销售方/购买方 | `chinese_invoice.py` | 0.95/0.80 |
| `circuit_invoice` | "Circuit ID" + "Charge Type" + PCCW/Console | `circuit_invoice.py` | 0.90/0.75 |
| `vat_invoice` | 增值税专用发票 + 抵扣联 | `vat_invoice.py` | 0.95/0.80 |
| `brand_logo` | single dominant color + low text | `color_pipeline.py` | 0.75/0.55 |
| `topology_diagram` | multiple nodes + connectors | `topology_detector.py` | 0.70/0.50 |
| `identity_document` | 姓名+证件号+身份证/护照/营业执照 | `identity_document.py` | 0.95/0.85 |
| `network_incident` | 运维事件 + MAC地址 + 端口 | (pending) | 0.80/0.60 |
| `general_document` | fallback — has text, no strong signal | (pass-through) | 0.70/0.50 |
| `unknown` | everything else | none | N/A |

## Key Rules (Never Violate)

1. **Never guess brand colors from LLM vision.** Always use `color_pipeline.py` (K-Means on pixels).
2. **Never guess topology from LLM.** Always use `topology_detector.py` (OpenCV contour).
3. **Confidence < threshold → BLOCK write.** Never write low-confidence data to Bitable.
4. **Always verify after write.** PostWriteVerifier reads back and compares field-by-field.
5. **Same image = same result.** Deterministic pipeline. Gate enforces this.
6. **Anti-scene enforcement.** Invoice keywords override structural signals. Invoice > Logo > Topology.

## Bitable Integration

Writes to Feishu Bitable with 4 tables:
- **Invoices** — all invoice records (chinese + circuit + vat), linked to Circuits
- **Circuits** — circuit details (Circuit ID, A-end, B-end, bandwidth, service type)
- **Bank Accounts** — payment bank accounts (account name, SWIFT, currency)
- **Entities** — company/individual entities (name, type, registration)

Bitable URL: `https://qwoyj0co016.feishu.cn/base/JLaGbJaW6aaj91s1PDecpYzenmf`

App token: `JLaGbJaW6aaj91s1PDecpYzenmf`

## Common Pitfalls

1. **PaddleOCR `.ocr()` → `.predict()` API change.** PaddleOCR 3.6 removed `.ocr()`. This pipeline uses `.predict()`.
2. **Invoice PDF pages mis-ordered.** Use `pdftotext -layout` not raw PDF text — layout preservation matters.
3. **Gate blocks Chinese invoices as "brand logo".** Fixed: `_extract_structural_features` sets `text_density=None` (not 0) so "low text density" rule doesn't false-fire.
4. **Bitable write fails silently.** Fixed: 3x exponential backoff retry (1s, 2s, 4s).
5. **Chinese invoice confused with general_document.** Fixed: anti-scene enforcement — invoice keywords override general-document structural scoring.
6. **Tianfeng logo misidentified as China Telecom red.** Fixed: Gate G5 (Text-Color Mismatch) + Brand SSOT. Actual color: #0084BD blue.
7. **Bank account direction wrong.** L4 semantic validator checks: payer ≠ payee. Tianfeng is payer → PCCW/Console Connect are payees.

## Verification Checklist

- [ ] PaddleOCR responds to `.predict()` successfully
- [ ] `pdftotext` available (`which pdftotext`)
- [ ] Feishu Bitable token set in env
- [ ] Run `python config/pipeline.py --test` for smoke test
- [ ] Test with all 4 Chinese invoice samples in `/root/.hermes/cache/documents/`
- [ ] Test with 26-page Tianfeng circuit invoice PDF
- [ ] Verify PostWriteVerifier reads back data correctly
- [ ] Verify learning_log.md auto-updates after runs