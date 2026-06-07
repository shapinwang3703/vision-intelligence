#!/usr/bin/env python3
"""
PDF Intelligence Pipeline V1
=============================
Phase 0: Structure Probe
Phase 1: Physical Route & Extract
Phase 2: Schema Detection  
Phase 3: Entity Extraction
Phase 4: Cross-page Merge
Phase 5: Output (JSON + Markdown)

Handles PDFs with text-native, scanned, and mixed content.
"""
import fitz, json, re, os, sys, time
from collections import defaultdict
from typing import List, Dict, Optional, Tuple
import warnings
warnings.warn(
    "pdf_intelligence.py is deprecated as a standalone entry point. "
    "Use recognition_pipeline.process_file() instead.",
    DeprecationWarning,
    stacklevel=2,
)

# ── Schema Registry ───────────────────────────────────────

SCHEMAS = {
    "invoice": {
        "keywords": ["Invoice", "Bill To", "Invoice No", "Due Date", "Invoice Date"],
        "fields": {
            "invoice_no":   r"Invoice No[\.\s]*\n?(\S+)",
            "invoice_date": r"Invoice Date\s*\n?(\d{4}-\d{2}-\d{2})",
            "due_date":     r"Due Date\s*\n?(\d{4}-\d{2}-\d{2})",
            "bill_period":  r"Bill Period\s*\n?(.+)",
            "customer":     r"Bill To\s*\n(.+?)(?:\n|$)",
            "total_due":    r"Total\s+(?:Amount|Due)\s*:?\s*\n?.*?([\d,]+\.?\d{2})",
            "currency":     r"(?:Amount|Currency)\s*\((\w+)\)",
            "circuit_ids":  r"(?:Circuit ID|Sales ID)[\s\S]*?^(\d+)\s+\S+\s+\S+\s+(.+?)(?:\n|$)",
        }
    },
    "bank_info": {
        "keywords": ["Bank", "SWIFT", "Account No", "账号", "HSBC"],
        "fields": {
            "bank_name":    r"Bank Name\s*:?\s*\n?(.+)",
            "swift_code":   r"SWIFT\s*(?:Code)?\s*:?\s*\n?(\S+)",
            "account_no":   r"Account No[\.\s]*:?\s*\n?(\S+)",
            "amount":       r"(?:Total Amount|Amount)\s*:?\s*\n?.*?([\d,]+\.?\d*)",
            "currency":     r"\((\w+)\)",
        }
    },
    "notes": {
        "keywords": ["Notes", "computer generated", "Late payment", "Please"],
        "fields": {}
    }
}

# ── Phase 0: Structure Probe ──────────────────────────────

def probe_pdf(pdf_path: str) -> Dict:
    """Analyze PDF structure: page count, text presence, images per page."""
    doc = fitz.open(pdf_path)
    pages = []
    total_images = 0
    
    for i in range(doc.page_count):
        page = doc[i]
        text = page.get_text()
        text_len = len(text.strip())
        images = page.get_images()
        total_images += len(images)
        
        # First meaningful line
        first_line = ""
        for line in text.split("\n"):
            line = line.strip()
            if line and len(line) > 3:
                first_line = line
                break
        
        pages.append({
            "page_num": i + 1,
            "text_len": text_len,
            "image_count": len(images),
            "has_text": text_len > 50,
            "first_line": first_line,
            "physical_type": "mixed" if (text_len > 50 and images) 
                           else "image_only" if (text_len < 50 and images)
                           else "text_native"
        })
    
    doc.close()
    return {
        "file": os.path.basename(pdf_path),
        "total_pages": len(pages),
        "total_images_embedded": total_images,
        "pages": pages
    }

# ── Phase 1: Text Extraction ──────────────────────────────

def extract_text(pdf_path: str) -> List[Dict]:
    """Extract full text from all pages using PyMuPDF."""
    doc = fitz.open(pdf_path)
    pages = []
    for i in range(doc.page_count):
        text = doc[i].get_text()
        pages.append({
            "page_num": i + 1,
            "text": text,
            "lines": [l.strip() for l in text.split("\n") if l.strip()]
        })
    doc.close()
    return pages

# ── Phase 2: Schema Detection ──────────────────────────────

def detect_schema(page_text: str) -> Tuple[str, float]:
    """
    Match page text against registered schemas.
    Returns (schema_name, confidence_score).
    """
    scores = {}
    for schema_name, schema_def in SCHEMAS.items():
        keywords = schema_def.get("keywords", [])
        if not keywords:
            continue
        
        # Score: how many keywords appear in the page text (first 500 chars is most reliable)
        sample = page_text[:500]
        hits = sum(1 for kw in keywords if kw.lower() in sample.lower())
        score = hits / len(keywords) if keywords else 0
        scores[schema_name] = round(score, 2)
    
    if not scores:
        return "unknown", 0.0
    
    best = max(scores, key=scores.get)
    return best, scores[best]

# ── Phase 3: Entity Extraction ────────────────────────────

def extract_entities(page_text: str, schema_name: str) -> Dict:
    """Extract structured fields from page text using schema field patterns."""
    if schema_name not in SCHEMAS:
        return {}
    
    fields = SCHEMAS[schema_name].get("fields", {})
    entities = {}
    
    for field_name, pattern in fields.items():
        match = re.search(pattern, page_text, re.MULTILINE | re.IGNORECASE)
        if match:
            value = match.group(1).strip()
            # Clean up: remove trailing whitespace/newlines within value
            value = " ".join(value.split())
            entities[field_name] = value
    
    # Special handling for invoice line items (circuit IDs + descriptions)
    if schema_name == "invoice":
        entities["line_items"] = extract_invoice_lines(page_text)
    
    return entities

def extract_invoice_lines(page_text: str) -> List[Dict]:
    """Extract individual line items from invoice (two formats supported)."""
    lines = page_text.split("\n")
    items = []
    
    # Format A: "1  TIA010-155832-S2E  SR252031  Recurring Service Charge  ...  135.42"
    # Format B: "Circuit ID\nTIA010-156829-D2E\n...\n1\nOne Time Commissioning Charge\n..."
    
    # Try Format A first
    in_items = False
    current_item = {}
    
    for i, line in enumerate(lines):
        stripped = line.strip()
        
        # Detect start of line items
        if "Invoice Currency" in stripped or re.match(r"Amount\(\w+\)", stripped):
            in_items = True
            continue
        
        if in_items and stripped == "":
            if current_item and "circuit_id" in current_item:
                items.append(current_item)
                current_item = {}
            continue
        
        if in_items and stripped:
            # Try Format A: numbered line with circuit ID
            line_match = re.match(r"^(\d+)\s+(\S+)\s+(\S+)", stripped)
            if line_match:
                if current_item and "circuit_id" in current_item:
                    items.append(current_item)
                    current_item = {}
                
                current_item["line_num"] = line_match.group(1)
                current_item["circuit_id"] = line_match.group(2)
                current_item["sales_id"] = line_match.group(3)
                
                amount_match = re.search(r"([\d,]+\.?\d{2})\s*$", stripped)
                if amount_match:
                    current_item["amount"] = float(amount_match.group(1).replace(",", ""))
                continue
            
            if current_item and "circuit_id" in current_item:
                amount_match = re.search(r"([\d,]+\.?\d{2})\s*$", stripped)
                if amount_match:
                    current_item["amount"] = float(amount_match.group(1).replace(",", ""))
    
    if current_item and "circuit_id" in current_item:
        items.append(current_item)
    
    # If Format A found nothing, try Format B
    if not items:
        items = extract_invoice_lines_format_b(lines)
    
    return items

def extract_invoice_lines_format_b(lines: List[str]) -> List[Dict]:
    """
    Format B: Each page has exactly 1 line item.
    Pattern:
      Circuit ID
      TIA010-156829-D2E
      ... (skip to line number)
      1
      One Time Commissioning Charge
      Console Connect L2 Connection - ...
      [amount on same or next line]
    """
    items = []
    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        
        # Detect "Circuit ID" marker
        if stripped == "Circuit ID" and i + 1 < len(lines):
            circuit_id = lines[i + 1].strip()
            
            # Validate: looks like a circuit ID
            if re.match(r"^\w+[\d-]+", circuit_id):
                item = {"circuit_id": circuit_id}
                
                # Scan forward for amount
                for j in range(i + 1, min(i + 20, len(lines))):
                    lj = lines[j].strip()
                    # Skip known headers
                    if lj in ["Commencement Date", "Ref", "Charge Type", "Description",
                               "From", "To", "Speed (K)", "Invoice Currency", "Amount(USD)",
                               "Amount(HKD)", "Customer Ref."]:
                        continue
                    
                    # Look for amount (number with 2 decimal places at end of line)
                    am = re.search(r"([\d,]+\.\d{2})\s*$", lj)
                    if am and j > i + 3:  # must be after the line number at least
                        item["amount"] = float(am.group(1).replace(",", ""))
                        # Collect description from lines between circuit_id and amount
                        desc_lines = []
                        for k in range(i + 2, j):
                            lk = lines[k].strip()
                            if lk and not re.match(r"^\d+$", lk) and lk not in [
                                "Commencement Date", "Ref", "Charge Type", "Description",
                                "From", "To", "Speed (K)", "Invoice Currency",
                                "Amount(USD)", "Amount(HKD)", "Customer Ref.", "0000-00-00"
                            ]:
                                desc_lines.append(lk)
                        item["description"] = " ".join(desc_lines)
                        break
                
                item["line_num"] = str(len(items) + 1)
                items.append(item)
        
        i += 1
    
    return items

# ── Phase 4: Cross-page Merge ──────────────────────────────

def merge_pages(pages: List[Dict]) -> List[Dict]:
    """
    Merge consecutive pages with the same schema into documents.
    Returns list of documents, each with merged text and entities.
    """
    documents = []
    current_doc = None
    
    for page in pages:
        schema = page.get("schema", "unknown")
        
        if current_doc is None or schema != current_doc["schema"]:
            # Start new document
            if current_doc:
                documents.append(current_doc)
            current_doc = {
                "schema": schema,
                "pages": [page["page_num"]],
                "texts": [page["text"]],
                "entities": [],
                "schema_confidence": page.get("schema_confidence", 0)
            }
        else:
            # Append to current
            current_doc["pages"].append(page["page_num"])
            current_doc["texts"].append(page["text"])
    
    if current_doc:
        documents.append(current_doc)
    
    # Merge entities per document
    for doc in documents:
        merged_text = "\n".join(doc["texts"])
        doc["entities"] = extract_entities(merged_text, doc["schema"])
        doc["merged_text"] = merged_text
        # Clean up
        del doc["texts"]
    
    return documents

# ── Phase 5: Output ────────────────────────────────────────

def generate_summary(documents: List[Dict], probe: Dict) -> str:
    """Generate Markdown summary report."""
    lines = []
    lines.append(f"# PDF Analysis Report — {probe['file']}")
    lines.append(f"")
    lines.append(f"**Pages:** {probe['total_pages']} | **Embedded images:** {probe['total_images_embedded']}")
    lines.append(f"**Documents detected:** {len(documents)}")
    lines.append("")
    
    # Per-document summary
    for i, doc in enumerate(documents, 1):
        schema = doc["schema"].upper()
        pages_str = f"pp. {doc['pages'][0]}" if len(doc["pages"]) == 1 else f"pp. {doc['pages'][0]}-{doc['pages'][-1]}"
        
        lines.append(f"## Doc {i}: {schema} ({pages_str})")
        lines.append("")
        
        ents = doc.get("entities", {})
        
        if schema == "INVOICE":
            lines.append(f"| Field | Value |")
            lines.append(f"|-------|-------|")
            for key in ["invoice_no", "invoice_date", "due_date", "customer", "total_due", "currency", "bill_period"]:
                if key in ents:
                    label = key.replace("_", " ").title()
                    lines.append(f"| {label} | {ents[key]} |")
            
            items = ents.get("line_items", [])
            if items:
                lines.append("")
                lines.append(f"**Line Items ({len(items)}):**")
                lines.append("")
                lines.append(f"| # | Circuit ID | Sales ID | Amount |")
                lines.append(f"|---|------------|----------|--------|")
                total = 0
                for item in items:
                    aid = item.get("circuit_id", "?")
                    sid = item.get("sales_id", "?")
                    amt = item.get("amount", 0)
                    total += amt
                    lines.append(f"| {item.get('line_num', '?')} | {aid} | {sid} | ${amt:.2f} |")
                lines.append(f"| | | **Total** | **${total:.2f}** |")
        
        elif schema == "BANK_INFO":
            lines.append(f"| Field | Value |")
            lines.append(f"|-------|-------|")
            for key in ["bank_name", "swift_code", "account_no", "amount", "currency"]:
                if key in ents:
                    label = key.replace("_", " ").title()
                    lines.append(f"| {label} | {ents[key]} |")
        
        elif schema == "NOTES":
            text = doc.get("merged_text", "")
            lines.append(f"```")
            lines.append(text[:500])
            if len(text) > 500:
                lines.append("... (truncated)")
            lines.append(f"```")
        
        elif schema == "UNKNOWN":
            text = doc.get("merged_text", "")
            lines.append(f"*No schema matched. Raw text:*")
            lines.append(f"```")
            lines.append(text[:300])
            lines.append(f"```")
        
        lines.append("")
    
    return "\n".join(lines)

# ── Main Entry Point ──────────────────────────────────────

def analyze_pdf(pdf_path: str, output_dir: str = None) -> Dict:
    """Full PDF intelligence pipeline."""
    if not os.path.exists(pdf_path):
        return {"error": f"File not found: {pdf_path}"}
    
    t0 = time.time()
    
    # Phase 0: Probe
    probe = probe_pdf(pdf_path)
    
    # Phase 1: Extract text
    pages_raw = extract_text(pdf_path)
    
    # Phase 2: Schema detection per page
    for page in pages_raw:
        schema_name, conf = detect_schema(page["text"])
        page["schema"] = schema_name
        page["schema_confidence"] = conf
    
    # Phase 3 is done inside merge
    # Phase 4: Merge
    documents = merge_pages(pages_raw)
    
    # Phase 5: Output
    summary = generate_summary(documents, probe)
    
    elapsed = int((time.time() - t0) * 1000)
    
    result = {
        "file": probe["file"],
        "probe": probe,
        "documents": documents,
        "summary_markdown": summary,
        "time_ms": elapsed
    }
    
    # Save outputs
    if output_dir is None:
        output_dir = os.path.dirname(pdf_path) or "."
    
    base = os.path.splitext(probe["file"])[0]
    
    # JSON
    json_path = os.path.join(output_dir, f"{base}_analysis.json")
    json_output = {
        "file": result["file"],
        "probe": result["probe"],
        "documents": result["documents"],
        "time_ms": result["time_ms"]
    }
    with open(json_path, "w") as f:
        json.dump(json_output, f, indent=2, ensure_ascii=False, default=str)
    
    # Markdown
    md_path = os.path.join(output_dir, f"{base}_report.md")
    with open(md_path, "w") as f:
        f.write(summary)
    
    print(f"[Pipeline] Complete in {elapsed}ms")
    print(f"  JSON: {json_path}")
    print(f"  Report: {md_path}")
    
    return result

# ── CLI ───────────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) > 1:
        pdf_path = sys.argv[1]
    else:
        pdf_path = "/root/.hermes/cache/documents/doc_90e5c8cdf677_PDF合并.pdf"
    
    result = analyze_pdf(pdf_path, "/tmp")
    
    if "error" in result:
        print(f"ERROR: {result['error']}")
        sys.exit(1)
    
    print(result["summary_markdown"])