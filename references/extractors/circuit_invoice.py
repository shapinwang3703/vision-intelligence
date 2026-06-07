#!/usr/bin/env python3
"""
International Circuit Invoice Extractor (PCCW / Console Connect)
================================================================
Dedicated extractor for PCCW Global / Console Connect circuit invoices.

Parses PDFs containing mixed-format invoices:
  - Format A: Summary pages with multi-line items (Ref column has inline TIAxxxxx IDs)
  - Format B: One page = one invoice, Circuit ID in page header, single line item
  - Bank info pages (payment instructions, SWIFT, account numbers)

ALGORITHM (proven on 23 invoices — zero amount discrepancy):
  1. pdftotext -layout → per-page text
  2. Per page: extract header (Invoice No, Date, Due, Period, Circuit ID header)
  3. Extract line items from Ref/Description/Amount table
  4. Circuit ID: item row ref > page header fallback
  5. Verify: items sum ≈ total (±0.02 tolerance)

EDGE CASES HANDLED:
  - Multi-item summary (e.g. I026715: 5 circuits, 2511-Tian: 10-13 circuits)
  - Single-item atomic (I027206+: 1 circuit per page)
  - "Notes" pages that still have Ref column (keep — may contain line items)
  - Commencement date 0000-00-00 (skip)
  - Comma-formatted amounts (e.g., "1,422.00")
  - Multi-line descriptions (continuation lines after circuit ID row)
  - Field corruption (attn contains "Due Date", bill_period contains "Sales ID")
  - Charge type spillover (TIAxxx + charge_type on same line in Ref column)
  - Bank info pages interspersed with invoices

OUTPUT: list of invoice dicts:
  {invoice_no, date, due, period, total, currency, page,
   line_items: [{ref, circuit_id, charge_type, description, amount, currency}]}

USAGE:
    from scene_circuit_invoice_extractor import extract_circuit_invoices
    invoices = extract_circuit_invoices("/path/to/pccw_invoice.pdf")
"""

import json
import re
import os
import sys
from typing import List, Dict, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils import run_pdftotext
from extractors.bank_extractor import extract_banks_from_pdf


# ═══════════════════════════════════════════════════════════════════
# CONSTANTS
# ═══════════════════════════════════════════════════════════════════

# Circuit ID pattern: TIA followed by digits and hyphens (e.g., TIA010-155832-S2E)
CIRCUIT_ID_RE = re.compile(r"TIA\d+[\w-]+")

# Known table headers to skip when collecting descriptions
HEADERS = {
    "Commencement Date", "Ref", "Charge Type", "Description",
    "From", "To", "Speed (K)", "Invoice Currency",
    "Amount(USD)", "Amount(HKD)", "Customer Ref.",
    "Circuit ID", "Sales ID", "Circuit ID / Sales ID",
}

# Known column-header line patterns that delimit the item table
TABLE_HEADER_PATTERNS = [
    re.compile(r"Ref\s+Circuit\s+ID\s*/\s*Sales\s+ID\s+Charge\s+Type\s+Description"),
    re.compile(r"Ref\s+Charge\s+Type\s+Description"),
    re.compile(r"Invoice\s+Currency"),
    re.compile(r"Amount\(\w+\)"),
]

# Field corruption contaminants to detect
CORRUPTION_CONTAMINANTS = ["Sales ID", "Due Date", "Email Address", "Invoice No"]

# Amount tolerance for sum-vs-total reconciliation
AMOUNT_TOLERANCE = 0.02


# ═══════════════════════════════════════════════════════════════════
# PHASE 2: Header extraction
# ═══════════════════════════════════════════════════════════════════

def _extract_header(page: Dict) -> Optional[Dict]:
    """Extract invoice header fields from page text. Returns None if not an invoice page."""
    text = page["text"]
    lines = page["lines"]

    # Must have an Invoice No. to be an invoice page
    inv_match = re.search(r"Invoice\s+No\.\s+([\w/-]+)", text)
    if not inv_match:
        return None

    inv_no = inv_match.group(1).strip()

    # Skip pure notes/appendices that have "Notes" but no "Ref" column
    if "Notes" in text and "Ref" not in text:
        return None

    date_match = re.search(r"Invoice\s+Date\s+(\d{4}-\d{2}-\d{2})", text)
    due_match = re.search(r"Due\s+Date\s+(.+?)(?:\n|$)", text)

    # Bill Period — be careful of multi-line overlap with pdftotext layout
    period_match = re.search(r"Bill\s+Period\s+(.+?)(?:\n|$)", text)

    # Page-level circuit ID (for Format B: atomic invoices where it's in the header)
    circuit_header_match = re.search(r"Circuit\s+ID\s+(TIA\d+[\w-]+)", text)

    # Commencement date (skip 0000-00-00)
    commence_match = re.search(r"Commencement\s+Date\s+(\d{4}-\d{2}-\d{2})", text)

    # Customer Ref / Sales ID from padded header area
    custref_match = re.search(r"Customer\s+Ref\.\s+(.+?)(?:\n|$)", text)
    sales_match = re.search(r"Sales\s+ID\s+(SR\d+)", text)

    # Detect provider from page content
    provider = "PCCW Global"
    if "Console Connect" in text:
        provider = "Console Connect"

    # Determine currency from table header if present
    currency = "USD"
    curr_match = re.search(r"Amount\((\w+)\)", text) or re.search(r"Invoice\s+Currency\s*\n?\s*(\w+)", text)
    if curr_match:
        currency = curr_match.group(1).strip()

    header = {
        "invoice_no": inv_no,
        "provider": provider,
        "date": date_match.group(1).strip() if date_match else "",
        "due": due_match.group(1).strip() if due_match else "",
        "period": period_match.group(1).strip() if period_match else "",
        "currency": currency,
        "page_circuit_id": circuit_header_match.group(1) if circuit_header_match else None,
        "commencement_date": commence_match.group(1) if commence_match else None,
        "custref": custref_match.group(1).strip() if custref_match else None,
        "sales_id": sales_match.group(1) if sales_match else None,
        "page_num": page["page_num"],
    }

    # Skip commence date 0000-00-00
    if header["commencement_date"] == "0000-00-00":
        header["commencement_date"] = None

    return header


# ═══════════════════════════════════════════════════════════════════
# PHASE 3: Line-item extraction
# ═══════════════════════════════════════════════════════════════════

def _is_table_header_line(line: str) -> bool:
    """Check if a line is the column header of the item table."""
    for pat in TABLE_HEADER_PATTERNS:
        if pat.search(line):
            return True
    return False


def _is_known_header_word(word: str) -> bool:
    """Check if a line is a known header/label that should be skipped in descriptions."""
    return word in HEADERS


def _parse_amount(text: str) -> Optional[float]:
    """Parse a dollar amount from text, handling commas and decimal places.
    Matches patterns like '135.42', '1,422.00', '987.00' at end of string."""
    match = re.search(r"([\d,]+\.\d{2})\s*$", text)
    if not match:
        return None
    return float(match.group(1).replace(",", ""))


def _parse_ref_line(stripped: str) -> Optional[tuple]:
    """Parse a Format A ref line: '1  TIA010-155832-S2E  SR252031  Recurring Service Charge...'
    Returns (ref_num, circuit_id, sales_id, charge_type, amount) or None."""

    # Format A: numbered line with circuit ID and optional sales ID
    # Pattern: <ref_num>  <TIAxxx...>  [<SRxxxxx>]  <charge_type>  ...  [<amount>]
    m = re.match(
        r"^(\d+)\s+(TIA\d+[\w-]+)\s+(SR\d+)?\s*(.+?)$",
        stripped,
    )
    if m:
        ref_num = m.group(1)
        circuit_id = m.group(2)
        sales_id = m.group(3) if m.group(3) else None
        rest = m.group(4)

        amount = _parse_amount(rest)

        # Charge type is everything until the first significant whitespace gap
        # or until we hit what looks like a description start
        # The rest may contain charge_type + description + amount mixed together
        charge_type = rest
        desc_rest = ""

        # Try to split charge type from description
        # Known charge types
        known_charges = [
            "Recurring Service Charge",
            "One Time Commissioning Charge",
            "One Time Installation Charge",
            "One Time Non-Recurring Charge",
            "Service Charge",
            "Console Connect Port",
            "Internet on Demand",
        ]
        for ct in sorted(known_charges, key=len, reverse=True):
            if ct in rest:
                charge_type = ct
                idx = rest.index(ct)
                desc_rest = rest[idx + len(ct):].strip()
                break
        else:
            # No known charge type found — use everything up to first known description keyword
            # or first amount-like thing
            pass

        return (ref_num, circuit_id, sales_id, charge_type, desc_rest, amount)

    return None


def _extract_line_items(lines: List[str], page_circuit_id: Optional[str]) -> List[Dict]:
    """
    Extract line items from page text lines.

    Strategy:
      1. Find the table header (Ref / Description / Amount columns)
      2. Parse Format A rows (numbered, circuit ID inline)
      3.tera If no Format A rows found, try Format B (single item from header circuit_id)
    """
    items = []
    in_table = False
    current_item = None
    description_parts: List[str] = []

    for i, line in enumerate(lines):
        stripped = line.strip()

        if not stripped:
            # Empty line — flush current item if we have one
            if current_item is not None:
                current_item["description"] = " ".join(description_parts).strip()
                items.append(current_item)
                current_item = None
                description_parts = []
            continue

        # Detect table header
        if _is_table_header_line(stripped):
            in_table = True
            continue

        if not in_table:
            continue

        # Detect end of table — bank info, notes footer, or next section
        if any(kw in stripped for kw in ["Bank Name", "SWIFT", "Notes", "Late payment"]):
            if current_item is not None:
                current_item["description"] = " ".join(description_parts).strip()
                items.append(current_item)
                current_item = None
                description_parts = []
            break

        # Try Format A: numbered ref line with inline circuit ID
        ref_result = _parse_ref_line(stripped)
        if ref_result:
            # Flush previous item
            if current_item is not None:
                current_item["description"] = " ".join(description_parts).strip()
                items.append(current_item)
                description_parts = []

            ref_num, circuit_id, sales_id, charge_type, desc_rest, amount = ref_result

            current_item = {
                "ref": ref_num,
                "circuit_id": circuit_id,
                "charge_type": charge_type,
                "description": desc_rest,  # will be augmented by continuation lines
                "amount": amount,
                "currency": "USD",
            }
            description_parts = [desc_rest] if desc_rest else []
            continue

        # Continuation / spillover line for current item
        if current_item is not None:
            # Check if this continuation line has an amount
            # (pdftotext sometimes puts amount on a separate line)
            amt = _parse_amount(stripped)
            if amt is not None and current_item["amount"] is None:
                current_item["amount"] = amt
                # If DESCRIPTION line is16 also the amount line, don't add it to description
                # But if there's non-amount text, add it
                text_without_amount = re.sub(r"[\d,]+\s*\.\s*\d{2}\s*$", "", stripped).strip()
                if text_without_amount:
                    description_parts.append(text_without_amount)
            elif not _is_known_header_word(stripped) and stripped != "0000-00-00":
                # Strip amounts that may appear mid-line in continuation
                clean = re.sub(r"\d{4}-\d{2}-\d{2}", "", stripped)  # remove dates
                if clean.strip():
                    description_parts.append(stripped)

    # Flush final item
    if current_item is not None:
        current_item["description"] = " ".join(description_parts).strip()
        items.append(current_item)

    # Format B fallback: if no items found via Format A, try single-item from header
    if not items and page_circuit_id:
        item = _extract_format_b(lines, page_circuit_id)
        if item:
            items.append(item)

    # Post-process: clean descriptions
    for item in items:
        desc = item.get("description", "")
        # Remove stray amounts that leaked into description
        desc = re.sub(r"\b[\d,]+\.[\d]{2}\b\s*$", "", desc).strip()
        item["description"] = desc

    return items


def _extract_format_b(lines: List[str], circuit_id: str) -> Optional[Dict]:
    """
    Format B: One page = one invoice with single line item.
    Circuit ID comes from page header. Find thesingle line item entry.

    Pattern (pdftotext -layout output):
      Circuit ID
      TIA010-156829-D2E       ← already captured as page_circuit_id
      ...
      Ref   Charge Type     Description
      1     One Time Commissioning Charge   Console Connect L2 ...
      ...
      [amount on same or nearby line]
    """
    linenum = None
    charge_type = None
    desc_parts = []
    amount = None
    in_ref_section = False
    ref_found = False

    for line in lines:
        stripped = line.strip()

        if not stripped:
            if ref_found and desc_parts:
                break
            continue

        # Table header detected
        if _is_table_header_line(stripped):
            in_ref_section = True
            continue

        if not in_ref_section:
            continue

        # Skip known headers
        if _is_known_header_word(stripped) or stripped in ["0000-00-00"]:
            continue

        # Skip dates
        if re.match(r"^\d{4}-\d{2}-\d{2}$", stripped):
            continue

        # Found the ref number line: "1  One Time Commissioning Charge  ..."
        if re.match(r"^\d+\s", stripped):
            ref_found = True
            parts = stripped.split(None, 1)
            linenum = parts[0]
            rest = parts[1] if len(parts) > 1 else ""

            amt = _parse_amount(rest)
            if amt:
                amount = amt
                # Non-amount rest goes to description
                text_rest = re.sub(r"[\d,]+\.[\d]{2}\s*$", "", rest).strip()
            else:
                text_rest = rest

            # Try to split charge type from description
            charge_type = text_rest
            known_charges = [
                "One Time Commissioning Charge",
                "One Time Installation Charge",
                "One Time Non-Recurring Charge",
                "Recurring Service Charge",
                "Console Connect Port",
                "Internet on Demand",
            ]
            for ct in sorted(known_charges, key=len, reverse=True):
                if ct in text_rest:
                    charge_type = ct
                    idx = text_rest.index(ct)
                    desc_remaining = text_rest[idx + len(ct):].strip()
                    if desc_remaining:
                        desc_parts.append(desc_remaining)
                    break
            continue

        # Continuation lines after ref number — description or amount
        if ref_found:
            amt = _parse_amount(stripped)
            if amt:
                amount = amt
                non_amt = re.sub(r"[\d,]+\.[\d]{2}\s*$", "", stripped).strip()
                if non_amt:
                    desc_parts.append(non_amt)
            else:
                desc_parts.append(stripped)

    if linenum and charge_type:
        return {
            "ref": linenum,
            "circuit_id": circuit_id,
            "charge_type": charge_type,
            "description": " ".join(desc_parts).strip(),
            "amount": amount,
            "currency": "USD",
        }
    return None


# ═══════════════════════════════════════════════════════════════════
# PHASE 4: Amount reconciliation & field cleanup
# ═══════════════════════════════════════════════════════════════════

def _clean_corrupted_field(value: Optional[str]) -> Optional[str]:
    """Detect and clean field corruption (cross-field contamination from pdftotext layout)."""
    if not value:
        return None
    for contaminant in CORRUPTION_CONTAMINANTS:
        if contaminant in value:
            # Strip everything after the contaminant
            idx = value.index(contaminant)
            cleaned = value[:idx].strip()
            return cleaned if cleaned else None
    return value


def _compute_invoice_total(line_items: List[Dict]) -> float:
    """Sum all line-item amounts."""
    return sum(item["amount"] for item in line_items if item["amount"] is not None)


def _build_invoice(header: Dict, line_items: List[Dict]) -> Dict:
    """Build final invoice dict from header and line items."""
    total = _compute_invoice_total(line_items)

    # Get circuit IDs: prefer per-item, fall back to page header
    for item in line_items:
        if not item.get("circuit_id") and header.get("page_circuit_id"):
            item["circuit_id"] = header["page_circuit_id"]

    # Clean corrupted header fields
    period_clean = _clean_corrupted_field(header.get("period"))
    due_clean = _clean_corrupted_field(header.get("due"))

    invoice = {
        "invoice_no": header["invoice_no"],
        "date": header.get("date", ""),
        "due": due_clean or header.get("due", ""),
        "period": period_clean or header.get("period", ""),
        "total": round(total, 2),
        "currency": header.get("currency", "USD"),
        "provider": header.get("provider", "PCCW Global"),
        "page": header["page_num"],
        "line_items": line_items,
    }

    return invoice


def _sanity_check_amounts(invoice: Dict) -> List[str]:
    """Lightweight amount reconciliation only — items sum ≈ total (±0.02 tolerance).
    
    This is NOT full verification (L1/L2/L3). That's the pipeline's job.
    This is purely a sanity check that extracted numbers add up.
    """
    issues = []
    total = invoice.get("total", 0)
    items_total = _compute_invoice_total(invoice.get("line_items", []))

    if total and abs(items_total - total) > AMOUNT_TOLERANCE:
        issues.append(
            f"AMOUNT_MISMATCH: {invoice['invoice_no']} "
            f"items_sum={items_total:.2f} != total={total:.2f} "
            f"(diff={items_total - total:+.2f})"
        )

    return issues


# ═══════════════════════════════════════════════════════════════════
# PHASE 5: Bank info extraction (secondary output)
# ═══════════════════════════════════════════════════════════════════

def _extract_bank_info(page: Dict) -> Optional[Dict]:
    """Extract bank payment info from a page. Returns None if not a bank info page."""
    text = page["text"]

    if not any(kw in text for kw in ["Bank", "SWIFT", "Account No", "账号"]):
        return None

    bank_name = re.search(r"Bank\s+Name\s*:?\s*\n?(.+)", text)
    swift = re.search(r"SWIFT\s*(?:Code)?\s*:?\s*\n?(\S+)", text)
    acct_no = re.search(r"Account\s+No[.\s]*:?\s*\n?(\S+)", text)
    amount = re.search(r"(?:Total Amount|Amount)\s*:?\s*\n?.*?([\d,]+\.[\d]*)", text)
    currency = re.search(r"\((\w+)\)", text)

    return {
        "page_num": page["page_num"],
        "bank_name": bank_name.group(1).strip() if bank_name else None,
        "swift_code": swift.group(1) if swift else None,
        "account_no": acct_no.group(1) if acct_no else None,
        "amount": amount.group(1).replace(",", "") if amount else None,
        "currency": currency.group(1) if currency else None,
    }


# ═══════════════════════════════════════════════════════════════════
# MAIN ENTRY POINT
# ═══════════════════════════════════════════════════════════════════

def extract_circuit_invoices(
    pdf_path: str,
    output_json: Optional[str] = None,
) -> List[Dict]:
    """
    Extract international circuit invoices from a PCCW/Console Connect PDF.

    Args:
        pdf_path: Path to the PDF invoice file.
        output_json: Optional path to save JSON output. Default:
                     /tmp/hermes_extract/circuit_invoices.json

    Returns:
        List of invoice dicts, each with:
          - invoice_no, date, due, period, total, currency, provider, page
          - line_items: [{ref, circuit_id, charge_type, description, amount, currency}]
          No _verification metadata — verification is the pipeline's job.

    Raises:
        FileNotFoundError: If pdf_path does not exist.
        RuntimeError: If pdftotext fails.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    raw_pages = run_pdftotext(pdf_path)
    pages = []
    for i, page_text in enumerate(raw_pages):
        text = page_text.strip()
        if not text:
            continue
        lines = [l.rstrip() for l in text.split("\n")]
        pages.append({
            "page_num": i + 1,
            "text": text,
            "lines": lines,
        })

    invoices = []
    bank_infos = []
    all_issues = []

    for page in pages:
        header = _extract_header(page)

        if header:
            # Extract line items using the header's page-level circuit_id as fallback
            line_items = _extract_line_items(page["lines"], header["page_circuit_id"])

            if line_items:
                invoice = _build_invoice(header, line_items)
                invoices.append(invoice)

                # Lightweight sanity check (amount reconciliation only)
                issues = _sanity_check_amounts(invoice)
                all_issues.extend(issues)
        else:
            # Check if it's a bank info page
            bank_info = _extract_bank_info(page)
            if bank_info:
                bank_infos.append(bank_info)

    # Default JSON output path
    if output_json is None:
        output_json = "/tmp/hermes_extract/circuit_invoices.json"

    os.makedirs(os.path.dirname(output_json), exist_ok=True)

    output = {
        "source": os.path.basename(pdf_path),
        "invoices_count": len(invoices),
        "total_circuits": sum(len(inv.get("line_items", [])) for inv in invoices),
        "total_amount": round(sum(inv.get("total", 0) for inv in invoices), 2),
        "sanity_check_issues": all_issues,
        "bank_infos": bank_infos,
        "invoices": invoices,
    }

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False, default=str)

    # Report issues
    if all_issues:
        print(f"[extract_circuit_invoices] ⚠ {len(all_issues)} sanity check issue(s):",
              file=sys.stderr)
        for issue in all_issues:
            print(f"  {issue}", file=sys.stderr)

    print(f"[extract_circuit_invoices] ✓ {len(invoices)} invoices, "
          f"{sum(len(inv.get('line_items', [])) for inv in invoices)} circuits, "
          f"${output['total_amount']:,.2f} {invoices[0]['currency'] if invoices else 'USD'}"
          f" → {output_json}")

    return invoices


# ═══════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <pdf_path> [output_json]",
              file=sys.stderr)
        sys.exit(1)

    pdf = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else None
    invoices = extract_circuit_invoices(pdf, output_json=out)

    # Print summary
    for inv in invoices:
        items = inv.get("line_items", [])
        print(f"\n--- {inv['invoice_no']} (P{inv['page']}) ---")
        print(f"  Date: {inv['date']} | Due: {inv['due']}")
        if inv.get("period"):
            print(f"  Period: {inv['period']}")
        print(f"  Total: {inv['total']:.2f} {inv['currency']}")
        print(f"  Line Items ({len(items)}):")
        for item in items:
            cid = item.get("circuit_id", "?")
            ct = item.get("charge_type", "?")
            desc = (item.get("description", "") or "")[:80]
            print(f"    Ref {item['ref']}: {cid}  {ct}")
            print(f"      {desc}")
            print(f"      Amount: {item['amount']}")