#!/usr/bin/env python3
"""
Bank Info Extractor
===================
Extracts bank payment information from PDF pages.

Usage:
    from extractors.bank_extractor import extract_banks_from_pdf
    bank_infos = extract_banks_from_pdf(pages)
"""

import re
from typing import List, Dict, Optional


def extract_banks_from_pdf(pages: List[Dict]) -> List[Dict]:
    """Extract bank payment info from a list of page dicts.
    
    Each page dict should have: {page_num, text, lines}
    
    Returns list of bank info dicts:
        {page_num, bank_name, swift_code, account_no, amount, currency}
    """
    bank_infos = []
    for page in pages:
        info = _extract_bank_info(page)
        if info:
            bank_infos.append(info)
    return bank_infos


def _extract_bank_info(page: Dict) -> Optional[Dict]:
    """Extract bank payment info from a single page. Returns None if not a bank info page."""
    text = page.get("text", "")

    if not any(kw in text for kw in ["Bank", "SWIFT", "Account No", "账号"]):
        return None

    bank_name = re.search(r"Bank\s+Name\s*:?\s*\n?(.+)", text)
    swift = re.search(r"SWIFT\s*(?:Code)?\s*:?\s*\n?(\S+)", text)
    acct_no = re.search(r"Account\s+No[.\s]*:?\s*\n?(\S+)", text)
    amount = re.search(r"(?:Total Amount|Amount)\s*:?\s*\n?.*?([\d,]+\.[\d]*)", text)
    currency = re.search(r"\((\w+)\)", text)

    return {
        "page_num": page.get("page_num"),
        "bank_name": bank_name.group(1).strip() if bank_name else None,
        "swift_code": swift.group(1) if swift else None,
        "account_no": acct_no.group(1) if acct_no else None,
        "amount": amount.group(1).replace(",", "") if amount else None,
        "currency": currency.group(1) if currency else None,
    }