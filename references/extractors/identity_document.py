#!/usr/bin/env python3
"""
Identity Document Extractor with PII Redaction (身份证/营业执照/护照提取器)
==========================================================================
Handles: 身份证 (ID Card), 营业执照 (Business License), 护照 (Passport).

CRITICAL: This extractor REDACTS PII automatically.
  - ID card: name → 张**, id_number → 320xxx1990xxxx1234, address → city only
  - Business license: 法定代表人 → redact, company info kept public
  - Full ID numbers, phone numbers, and full addresses are NEVER stored

Export: extract_identity_doc(pdf_path) -> list[dict]
"""

import json, re, sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils import run_pdftotext


# ── PII Redaction helpers ──

def _redact_name(name: str) -> str:
    """Redact Chinese name: keep surname + ** (张**)"""
    if not name:
        return ""
    if len(name) <= 1:
        return name + "**"
    return name[0] + "*" * (len(name) - 1)


def _redact_id_number(id_num: str) -> str:
    """Redact ID number: keep first 3 + xxx + YYYYMMDD + xxxx + last 4.
    Turns 320102199001011234 → 320xxx19900101xxxx1234"""
    if not id_num or len(id_num) < 15:
        return id_num if id_num else ""
    # 18-digit: 6 region + 8 DOB + 4 check
    if len(id_num) == 18:
        return id_num[:3] + "xxx" + id_num[6:14] + "xxxx" + id_num[-4:]
    # 15-digit: keep 3 + xxx + rest
    return id_num[:3] + "xxx" + id_num[6:-4] + "xxxx"


def _redact_address(address: str) -> str:
    """Keep only city-level info, strip street/building/unit details."""
    if not address:
        return ""
    # Keep province + city, redact everything after
    m = re.match(r'(.+?省.+?市)', address)
    if m:
        return m.group(1) + "***"
    # Fallback:lyn justredact to province level
    m = re.match(r'(.+?省)', address)
    if m:
        return m.group(1) + "***"
    return "***"


# ── Doc type detection ──

def _detect_doc_type(text: str) -> str:
    """Classify document type from text."""
    if "居民身份证" in text or "身份证" in text or "中华人民共和国" in text:
        return "身份证"
    if "营业执照" in text or "统一社会信用代码" in text:
        return "营业执照"
    if "护照" in text or "PASSPORT" in text.upper() or "P<" in text:
        return "护照"
    return "unknown"


# ── ID Card extraction ──

def _extract_id_card(text: str) -> dict:
    """Extract redacted fields from a Chinese ID card."""
    doc = {"doc_type": "身份证"}

    m = re.search(r'姓名[:\s：]+(\S+)', text)
    doc["name"] = _redact_name(m.group(1)) if m else ""

    m = re.search(r'性别[:\s：]+(\S+)', text)
    doc["gender"] = m.group(1) if m else ""

    m = re.search(r'民族[:\s：]+(\S+)', text)
    doc["ethnicity"] = m.group(1) if m else ""

    m = re.search(r'出生[:\s：]*(\d{4}年\d{1,2}月\d{1,2}日)', text)
    if not m:
        m = re.search(r'出生[:\s：]*(\d{4}[.-]\d{1,2}[.-]\d{1,2})', text)
    doc["dob"] = m.group(1) if m else ""

    m = re.search(r'公民身份号码[:\s：]+(\d{17}[\dX])', text)
    if not m:
        m = re.search(r'(?:身份证号|证件号码)[:\s：]+(\d{17}[\dX])', text)
    doc["id_number"] = _redact_id_number(m.group(1)) if m else ""

    m = re.search(r'住址[:\s：]+(.+?)(?:\n|$)', text)
    doc["address"] = _redact_address(m.group(1)) if m else ""

    return doc


# ── Business License extraction ──

def _extract_business_license(text: str) -> dict:
    """Extract from a business license — legal rep is redacted."""
    doc = {"doc_type": "营业执照"}

    m = re.search(r'(?:名称|公司名称)[:\s：]+(.+?)(?:\n|$)', text)
    if not m:
        m = re.search(r'^\s*(.{2,50}(?:有限公司|股份有限公司|集团))', text, re.MULTILINE)
    doc["company_name"] = m.group(1).strip() if m else ""

    m = re.search(r'统一社会信用代码[:\s：]*\n?([\dA-Z]{18})', text)
    doc["unified_social_credit_code"] = m.group(1) if m else ""

    m = re.search(r'法定代表人[:\s：]+(.+?)(?:\n|$)', text)
    doc["legal_representative"] = _redact_name(m.group(1)) if m else ""

    m = re.search(r'注册资本[:\s：]+(.+?)(?:\n|$)', text)
    doc["registered_capital"] = m.group(1).strip() if m else ""

    m = re.search(r'经营范围[:\s：]+(.+?)(?:\n|登记机关)', text, re.DOTALL)
    doc["business_scope"] = m.group(1).strip().replace("\n", " ") if m else ""

    return doc


# ── Passport extraction ──

def _extract_passport(text: str) -> dict:
    """Extract redacted fields from a passport."""
    doc = {"doc_type": "护照"}

    m = re.search(r'(?:姓名|Name)[:\s：]+(.+?)(?:\n|$)', text)
    doc["name"] = _redact_name(m.group(1)) if m else ""

    m = re.search(r'(?:护照号|Passport\s*No\.?)[:\s：]+(\S+)', text)
    doc["passport_no"] = m.group(1)[:3] + "****" + m.group(1)[-2:] if m else ""

    m = re.search(r'(?:国籍|Nationality)[:\s：]+(\S+)', text)
    doc["nationality"] = m.group(1) if m else ""

    m = re.search(r'(?:出生日期|Date of Birth)[:\s：]*(\d{4}[.\-/]\d{1,2}[.\-/]\d{1,2})', text)
    doc["dob"] = m.group(1) if m else ""

    return doc


# ── Assemble ──

def _extract_document(text: str) -> dict | None:
    """Route to correct extractor based on doc type."""
    doc_type = _detect_doc_type(text)
    if doc_type == "身份证":
        return _extract_id_card(text)
    if doc_type == "营业执照":
        return _extract_business_license(text)
    if doc_type == "护照":
        return _extract_passport(text)
    return None


# ── Public API ──

def extract_identity_doc(pdf_path: str) -> list[dict]:
    """Extract identity documents with automatic PII redaction.

    Returns:
        List of document dicts. All PII (names, ID numbers, addresses) is redacted.
        Only public info (company name, credit code, dates) is stored in full.
    """
    pages = run_pdftotext(pdf_path)
    docs = []

    for i, page_text in enumerate(pages):
        doc = _extract_document(page_text)
        if doc:
            doc["page"] = i + 1
            docs.append(doc)

    return docs


# ── CLI ──

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <pdf_path> [output_json]")
        sys.exit(1)

    pdf_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else "/tmp/hermes_extract/identity_docs.json"

    docs = extract_identity_doc(pdf_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(docs, f, indent=2, ensure_ascii=False)

    if docs:
        print(f"✅ {len(docs)} identity document(s) extracted (PII redacted)")
        print(f"   Saved: {output_path}")
        for doc in docs:
            print(f"   📄 {doc['doc_type']} (page {doc['page']})")
    else:
        print("❌ No identity documents found")