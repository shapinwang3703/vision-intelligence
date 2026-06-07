# Scene Taxonomy — Vision Intelligence Recognition Pipeline

> All known file/document scenes with detection signals, extractor, verifier, and known pitfalls.
> This is the authoritative reference for the `RecognitionPipeline` orchestrator.

---

## Scene Overview

| # | Scene ID | Label (EN) | Label (ZH) | Priority |
|---|----------|-------------|-------------|----------|
| 1 | `chinese_invoice` | Chinese Electronic Invoice | 电子发票 | High |
| 2 | `circuit_invoice` | Circuit/Telecom Invoice | 电路发票 | High |
| 3 | `network_incident` | Network Incident Report | 运维事件 | Medium |
| 4 | `brand_logo` | Brand Logo / Icon | 品牌标识 | Low |
| 5 | `topology_diagram` | Network Topology Diagram | 网络拓扑图 | Medium |
| 6 | `general_document` | General Document | 通用文档 | Fallback |

---

## 1. `chinese_invoice` — 电子发票

### Description
Chinese electronic VAT invoices (增值税电子发票), issued in China. Distinctive red header, structured tabular layout, standardized field naming.

### Detection Signals

**Required Keywords (all should be present):**
- `发票`
- `发票号码` / `发票代码`

**Strong Signals (any 2+ → high confidence):**
- `价税合计`
- `购买方` / `销售方`
- `纳税人识别号`
- `开票日期`
- `校验码`

**Supporting Signals (bonus):**
- `电子发票`, `增值税`, `普通发票`, `专用发票`
- `货物或应税劳务`, `服务名称`
- `规格型号`, `单位`, `数量`, `单价`, `金额`, `税率`, `税额`

**Structural Features:**
- Text density: **high** — many text regions
- Table presence: **likely** — tabular line-item structure
- Color profile: **red_header** — red stamp/seal at top is common
- Dominant colors: 3-5 (red, black, white, blue)
- **Detector signals:** `dual_column_layout` (buyer/seller), `tabular_structure` (spec columns), `tax_rate_column` (税率/%), `invoice_number_field` (发票号码)

### Extraction

| Field | Extractor | Notes |
|-------|-----------|-------|
| All | `deepseek_invoice_extractor` | LLM-based structured extraction |
| Fallback | `general_ocr_extractor` | Basic OCR if LLM unavailable |

**Key fields to extract:**
- `invoice_no`, `invoice_code`, `invoice_date`
- `buyer` { name, tax_id, address, phone, bank }
- `seller` { name, tax_id, address, phone, bank }
- `line_items` [{ project_name, spec, unit, quantity, unit_price, amount, tax_rate, tax_amount }]
- `total_amount`, `grand_total`, `grand_total_upper`

### Verification

| Verifier | Method |
|----------|--------|
| `invoice_verifier` | L1 (structural integrity) + L2 (rule conflict) + L3 (confidence scoring) |

| Gate Thresholds | auto=0.95, flag=0.80 |

### Known Pitfalls
- OCR may confuse `O` and `0` in invoice numbers
- `价税合计` may be misread as `价税合计` (font variation)
- Chinese financial capital numbers (大写金额) parsing edge cases with `零`
- Multi-page PDFs where page 2 has different layout than page 1
- QR code regions may cause OCR confusion

---

## 2. `circuit_invoice` — Circuit/Telecom Invoice

### Description
Telecom circuit invoices from providers like PCCW Global, Console Connect. English-language, structured around circuit IDs, charge types (MRC/NRC), bandwidth specifications.

### Detection Signals

**Required Keywords:**
- `Invoice` (must be present)

**Strong Signals (any 2+ → high confidence):**
- `Circuit ID`
- `Charge Type`
- `Sales ID`
- `Bill Period`
- `Due Date`

**Supporting Signals:**
- `PCCW`, `Console Connect`
- `Bandwidth`, `MRC`, `NRC`
- `Cross Connect`, `IP Transit`, `DIA`
- `Port Charge`, `Installation`

**Structural Features:**
- Text density: **medium**
- Table presence: **likely** — line-item table with circuit details
- Color profile: **corporate_blue** — often blue-accented headers
- Language: **English** dominant
- **Detector signals:** `tabular_structure` (Ref/Circuit/Description headers), `invoice_number_field` (Invoice No.)

### Extraction

| Field | Extractor | Notes |
|-------|-----------|-------|
| All | `deepseek_invoice_extractor` | Same extractor as chinese_invoice, different prompt |
| Fallback | `pdf_intelligence` | PDF-native extraction for text-based PDFs |

**Key fields:**
- `invoice_no`, `invoice_date`, `due_date`, `bill_period`
- `customer`, `attn`
- `currency`, `total_due`
- `line_items` [{ circuit_id, sales_id, charge_type, description, amount }]

### Verification

| Verifier | Method |
|----------|--------|
| `invoice_verifier` | L1 + L2 adapted for circuit invoices |

| Gate Thresholds | auto=0.95, flag=0.80 |

### Known Pitfalls
- `Sales ID` may bleed into `Attn` field (field corruption)
- Amount reconciliation: sum of line items vs total may differ slightly due to tax rounding
- Multi-currency: invoices may mix USD and local currency
- PDF text extraction sometimes misses text in images/scanned tables

---

## 3. `network_incident` — 运维事件

### Description
Network incident/outage reports, operations events. Often from ticketing systems, email notifications. Mix of Chinese (运维事件) and English technical terms (error-down, MAC flapping).

### Detection Signals

**Strong Signals (any 1+ → high confidence):**
- `运维事件`
- `故障` / `告警`
- `恢复时间` / `影响范围` / `根因分析`

**Supporting Signals:**
- `error-down`, `MAC`, `flapping`
- `link down`, `interface`
- `RFO` (Reason for Outage)
- `downtime`, `outage`, `incident`, `ticket`

**Structural Features:**
- Text density: **medium**
- Timeline presence: **likely** — datetime ranges, duration
- Key-value pairs: **high** — field:value format common
- Table presence: **possible** — sometimes tabular events
- **Detector signals:** `tabular_structure` (incident reports often in table form)

### Extraction

| Field | Extractor | Notes |
|-------|-----------|-------|
| All | `deepseek_incident_extractor` | LLM-based incident extraction |
| Fallback | `general_ocr_extractor` | Best-effort OCR |

**Key fields:**
- `incident_id`, `ticket_id`
- `event_type`, `severity`, `status`
- `start_time`, `end_time`, `duration`
- `affected_devices`, `affected_services`
- `root_cause`, `resolution`
- `summary`, `impact_scope`

### Verification

| Verifier | Method |
|----------|--------|
| `incident_verifier` | Checks event_type/incident_type presence, date sanity |

| Gate Thresholds | auto=0.85, flag=0.65 |

### Known Pitfalls
- Screenshots from WeChat/Lark with low resolution
- Mixed Chinese+English text may confuse single-language OCR
- Timestamps in various formats (ISO, Chinese, relative)
- Emoji/rich-text in chat screenshots

---

## 4. `brand_logo` — 品牌标识

### Description
Brand logos, icons, emblems. Minimal text, strong color identity. Detected primarily by structural features (not keywords, since logos have almost no text).

### Detection Signals

**Required Keywords:** *(none — logos are visual, not textual)*

**Strong Signals:** *(none)*

**Supporting Signals:** *(none — detected structurally)*

**Structural Features (ALL of these suggest logo):**
- Text density: **low** (near zero text words)
- Dominant color ratio: > 60% single color
- Color cluster count: 1-4 distinct colors
- Text word count: < 10 words total
- Edge density: varies (simple logos → low, complex emblems → medium)
- Laplacian std (texture): generally low
- **Detector signals:** none (logos are purely visual/color-based)

### Extraction

| Field | Extractor | Notes |
|-------|-----------|-------|
| Colors | `color_pipeline` | K-Means palette extraction + brand SSOT match |
| Shapes | N/A | Future: shape detection |
| Texts | `general_ocr_extractor` | Minimal — often just one word or brand name |

**Key fields:**
- `palette` [{ hex, ratio, hsl, name }]
- `primary_colors`, `color_count`
- `detected_type` (wordmark/lettermark/icon_only/emblem/combination/abstract)
- `text_content` (brand name if present)
- `brand_match` (if matched against SSOT)

### Verification

| Verifier | Method |
|----------|--------|
| `logo_verifier` | Checks detected_type validity, palette structure |

| Gate Thresholds | auto=0.75, flag=0.55 |

### Known Pitfalls
- May be confused with simple diagrams (2-shape topology could pass as icon)
- White/transparent backgrounds inflate dominant color ratio
- Watermarks on documents could trigger false logo detection
- Very small logos (favicon size) have very limited color information

---

## 5. `topology_diagram` — 网络拓扑图

### Description
Network topology diagrams showing devices (routers, switches, firewalls) and connections. Nodes + connectors + labels. Detection is structural-heavy.

### Detection Signals

**Required Keywords:** *(none — diagrams are visual)*

**Strong Signals:** *(none)*

**Supporting Signals (bonus, if OCR text contains):**
- `router`, `switch`, `firewall`, `core`, `edge`, `spine`, `leaf`
- `10G`, `40G`, `100G`
- `LACP`, `BGP`, `OSPF`, `VLAN`

**Structural Features:**
- Node count: ≥ 3 (circles, rectangles, diamonds)
- Connector lines: **high** — many straight/orthogonal lines between nodes
- Edge density: > 0.06 (many structural edges)
- Circle count: ≥ 3 (if using HoughCircles)
- Text density: **medium** — labels on nodes/links
- Color profile: varied, often multi-color
- **Detector signals:** `image_has_text` (annotated topology = text on diagram), `node_count_min` (≥3 circles/nodes)

### Extraction

| Field | Extractor | Notes |
|-------|-----------|-------|
| Primitives | `topology_detector_v5` | 10 shape primitives (circle, diamond, rect, cylinder, cloud, arrow, line, text_label, group_box, cross_intersection) |
| OCR Labels | `general_ocr_extractor` | Text labels on/around nodes |
| Connections | `topology_detector_v5` | Line-based link detection |

**Key fields:**
- `nodes` [{ id, type, bbox, label, status }]
- `links` [{ source_node_id, target_node_id, label, style }]
- `primitives` [{ type, bbox, confidence }]

### Verification

| Verifier | Method |
|----------|--------|
| `topology_verifier` | Checks node count ≥ 2, orphan nodes, link presence, rejected node ratio |

| Gate Thresholds | auto=0.80, flag=0.60 |

### Known Pitfalls
- V4→V5: diamond overcount (~114% fixed), cross-intersection overcount (~139% fixed)
- Nested/grouped nodes may be missed or double-counted
- Low-resolution screenshots lose fine connector lines
- Icons with company logos inside topology diagrams may confuse classification
- Text labels outside bounding boxes may be orphaned

---

## 6. `general_document` — 通用文档 (Fallback)

### Description
Catch-all for any document that doesn't match the above scenes. Contracts, reports, manuals, email threads, presentations, etc.

### Detection Signals

**Activated when:** No other scene exceeds threshold confidence.

**Structural Features:**
- Text density: **medium-high** (general text)
- **Detector signals:** `text_length` (long text = likely a document)

### Extraction

| Field | Extractor | Notes |
|-------|-----------|-------|
| All | `deepseek_general_extractor` | LLM-based general document understanding |
| Fallback | `pdf_intelligence` | PDF-native extraction pipeline |

### Verification

| Verifier | Method |
|----------|--------|
| `judge_engine` | 5-dimension validation: structural, cross-engine, anti-hallucination, confidence sanity, domain-specific |

| Gate Thresholds | auto=0.85, flag=0.55 |

### Known Pitfalls
- Very broad category — extraction quality varies greatly
- No domain-specific verification rules apply
- Fallback should improve as more scenes are added to taxonomy

---

## Pipeline Decision Flow

```
File Upload
    │
    ▼
SceneClassifier (scores all 6 scenes + unknown)
    │
    ├── chinese_invoice ≥ threshold ──► deepseek_invoice_extractor + invoice_verifier
    ├── circuit_invoice ≥ threshold ──► deepseek_invoice_extractor + invoice_verifier
    ├── network_incident ≥ threshold ─► deepseek_incident_extractor + incident_verifier
    ├── brand_logo ≥ threshold ───────► color_pipeline + logo_verifier
    ├── topology_diagram ≥ threshold ─► topology_detector_v5 + topology_verifier
    └── general_document / low conf ─► deepseek_general_extractor + judge_engine
                                           │
                                           ▼
                                      WriteGate
                                      ┌─ AUTO_WRITE: confidence ≥ 0.9, no issues
                                      ├─ FLAGGED: write but mark, confidence × multiplier
                                      └─ BLOCKED: do not write, log reason
                                           │
                                           ▼
                                   PostWriteVerify (sample readback)
                                           │
                                           ▼
                                  LearningLoop (log + stats)
```

---

## Confidence Thresholds Reference

| Stage | AUTO_WRITE | WRITE_WITH_FLAG | BLOCKED |
|-------|------------|-----------------|---------|
| Scene Classifier | ≥ 0.8 | 0.3 - 0.8 | < 0.3 |
| Verifier (Invoice) | ≥ 0.9 | 0.7 - 0.9 | < 0.7 |
| Verifier (Judge) | score ≥ 0.9 | 0.5 - 0.9 | < 0.5 |
| WriteGate | no rules triggered | 1+ flag rules | any block rule |

---

## Adding a New Scene

1. Add the scene to `Scene` enum in `recognition_pipeline.py`
2. Add detection signals to `SCENE_SIGNALS` dict
3. Create extractor route in `EXTRACTOR_ROUTES` dict
4. Add verifier if domain-specific
5. Add to this taxonomy document
6. Re-run pipeline to gather accuracy stats for new scene

---

*Last updated: 2026-06-07*
*Pipeline version: recognition_pipeline.py v1.0.0*