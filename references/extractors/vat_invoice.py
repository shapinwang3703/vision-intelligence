#!/usr/bin/env python3
"""
Chinese VAT Special Invoice Extractor (增值税专用发票提取器)
=============================================================
Dedicated extractor for Chinese VAT special invoices (增值税专用发票).

Handles the 3-section format unique to VAT special invoices:
  - 发票联 (Invoice copy)
  - 抵扣联 (Deduction copy)
  - 记账联 (Accounting copy)

Key differences from regular electronic invoices:
  - Separate fields: 不含税金额 (pre-tax amount), 税额 (tax), 含税金额 (total)
  - 校验码 (verification code) for authenticity
  - 备注 (remarks) — may contain contract numbers
  - Multi-copy structure means the same fields may appear 3 times

Algorithm: pdftotext -layout → header parsing → line-item + totals extraction

Export: extract_vat_invoice(pdf_path) -> list[dict]
"""

import json, re, sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils import run_pdftotext


def _is_vat_invoice(text: str) -> bool:
    """Check if a page is a VAT special invoice."""
    signals = ["增值税专用发票", "发票号码", "校验码"]
    return all(s in text for s in signals)


# ── Header parsing ──

def _parse_header(text: str) -> dict:
    """Extract invoice-level metadata."""
    h = {}

    m = re.search(r'发票号码[:\s：]+(\d{8,20})', text)
    h["invoice_no"] = m.group(1) if m else None

    m = re.search(r'开票日期[:\s：]+(\d{4}年\d{2}月\d{2}日)', text)
    if m:
        h["invoice_date"] = m.group(1)
    else:
        m = re.search(r'开票日期[:\s：]+([\d-]+)', text)
        h["invoice_date"] = m.group(1) if m else None

    m = re.search(r'校验码[:\s：]+(\d{20})', text)
    h["verification_code"] = m.group(1) if m else None

    h["invoice_type"] = "增值税专用发票"

    return h


def _parse_parties(text: str) -> dict:
    """Extract buyer and seller info."""
    result = {"buyer": {}, "seller": {}}

    tax_ids = re.findall(r'纳税人识别号[:\s：]+(\d{15,20})', text)
    if not tax_ids:
        tax_ids = re.findall(r'统一社会信用代码[^\n]{0,30}?([\dA-Z]{18})', text)
    if len(tax_ids) >= 2:
        result["buyer"]["tax_id"] = tax_ids[0]
        result["seller"]["tax_id"] = tax_ids[1]

    for line in text.split("\n"):
        if (("购" in line or "买" in line) and ("销" in line or "售" in line)
                and "称" in line):
            parts = re.split(r'\s{3,}(?:销|售)\s*(?:名\s*称[:\s：]+)?', line)
            if len(parts) >= 2:
                result["buyer"]["name"] = re.sub(
                    r'^.*?名\s*称[:\s：]+\s*', '', parts[0]).strip()
                result["seller"]["name"] = parts[1].strip()
            break

    return result


def _parse_totals(text: str) -> dict:
    """Extract pre-tax amount, tax, and grand total."""
    totals = {}

    m = re.search(r'不含税金额[:\s：]*\s*¥?([\d,]+\\.?\\d*)', text)
    if m:
        totals["pre_tax_amount"] = float(m.group(1).replace(",", ""))

    m = re.search(r'税额[:\s：]*\s*¥?([\d,]+\\.?\\d*)', text)
    if m:
        totals["total_tax"] = float(m.group(1).replace(",", ""))

    m = re.search(r'价税合计.*?[（(]大写[）)][：:\s]*([\u4e00-\u9fff〇壹贰叁肆伍陆柒捌玖拾佰仟万亿零整]+)', text)
    if m:
        totals["grand_total_upper"] = m.group(1).strip()

    m = re.search(r'[（(]小写[）)][：:\s]*¥?([\d,]+\\.?\\d*)', text)
    if m:
        totals["grand_total"] = float(m.group(1).replace(",", ""))

    m = re.search(r'备注[:\s：]*(.+?)(?:\n|$)', text)
    if m:
        totals["remarks"] = m.group(1).strip()

    return totals


def _parse_line_items(text: str) -> list[dict]:
    """Parse line-item table rows."""
    items = []
    m = re.search(r'货物或应税劳务.*?\n(.*?)(?:合\s+计|价税合计)', text, re.DOTALL)
    if not m:
        return items

    for line in m.group(1).strip().split("\n"):
        stripped = line.strip()
        if not stripped:
            continue

        item = {}
        cat_match = re.match(r'\*([^*]+)\*(.+)', stripped)
        if cat_match:
            item["category"] = cat_match.group(1)
            rest = cat_match.group(2).strip()
        else:
            rest = stripped

        # Amount / tax amount / tax rate at end
        amt_match = re.search(r'([\d,]+\\.?\\d*)\s+([\d.]+)%\s+([\d,]+\\.?\\d*)', rest)
        if amt_match:
            item["amount"] = float(amt_match.group(1).replace(",", ""))
            item["tax_rate"] = float(amt_match.group(2))
            item["tax_amount"] = float(amt_match.group(3).replace(",", ""))
            rest = re.sub(r'[\d,]+\\.?\d*\s+[\d.]+%\s+[\d,]+\\.?\d*', '', rest).strip()

        parts = re.split(r'\s{3,}', rest)
        if parts:
            item["project_name"] = parts[0].strip()
        if len(parts) >= 2:
            item["spec"] = parts[1].strip()

        items.append(item)

    return items


def _assemble_invoice(text: str) -> dict | None:
    """Full pipeline for one invoice page."""
    if not _is_vat_invoice(text):
        return None

    return {
        "invoice_no": _parse_header(text).get("invoice_no"),
        "invoice_date": _parse_header(text).get("invoice_date"),
        "invoice_type": "增值税专用发票",
        "verification_code": _parse_header(text).get("verification_code"),
        "buyer": _parse_parties(text).get("buyer", {}),
        "seller": _parse_parties(text).get("seller", {}),
        "pre_tax_amount": _parse_totals(text).get("pre_tax_amount"),
        "total_tax": _parse_totals(text).get("total_tax"),
        "grand_total": _parse_totals(text).get("grand_total"),
        "grand_total_upper": _parse_totals(text).get("grand_total_upper", ""),
        "remarks": _parse_totals(text).get("remarks", ""),
        "line_items": _parse_line_items(text),
    }


# ── Public API ──

def extract_vat_invoice(pdf_path: str) -> list[dict]:
    """Extract VAT special invoices from a PDF.

    Returns:
        List of invoice dicts with: invoice_no, invoice_date, invoice_type,
        verification_code, buyer, seller, pre_tax_amount, total_tax,
        grand_total, grand_total_upper, remarks, line_items, page.
    """
    pages = run_pdftotext(pdf_path)
    invoices = []

    for i, page_text in enumerate(pages):
        inv = _assemble_invoice(page_text)
        if inv:
            inv["page"] = i + 1
            invoices.append(inv)

    return invoices


# ── CLI ──

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <pdf_path> [output_json]")
        sys.exit(1)

    pdf_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else "/tmp/hermes_extract/vat_invoices.json"

    invoices = extract_vat_invoice(pdf_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(invoices, f, indent=2, ensure_ascii=False)

    if invoices:
        print(f"✅ {len(invoices)} VAT invoice(s) extracted")
        print(f"   Saved: {output_path}")
        for inv in invoices:
            print(f"   📄 {inv['invoice_no']}: 校验码={inv.get('verification_code','')} "
                  f"税前=¥{inv.get('pre_tax_amount','')}")
    else:
        print("❌ No VAT special invoices found")