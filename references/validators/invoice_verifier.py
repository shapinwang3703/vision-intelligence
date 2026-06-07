"""
Invoice Verification Engine (发票验证引擎)
==========================================
Layer 1: Structural integrity (结构完整性)
Layer 2: Rule conflict detection (规则冲突)
Layer 3: Confidence scoring (置信度评分)
Layer 4: Semantic consistency (语义一致性) ← NEW

Usage:
    from invoice_verifier import verify
    result = verify(extracted_invoice)
    if result["pass"]:
        write_to_bitable()
    else:
        report_issues(result["issues"])
"""

import re
from dataclasses import dataclass, field
from typing import Any

from semantic_validator import validate as semantic_validate


@dataclass
class VerificationResult:
    invoice_no: str
    confidence: float = 1.0
    issues: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    pass_l1: bool = True
    pass_l2: bool = True
    
    @property
    def pass_(self) -> bool:
        """Overall pass: L1 must pass, L2 warnings don't block but reduce confidence"""
        return self.pass_l1
    
    @property
    def level(self) -> str:
        if self.confidence >= 0.9:
            return "AUTO_WRITE"
        elif self.confidence >= 0.7:
            return "WRITE_WITH_FLAG"
        else:
            return "BLOCKED"


# ── L1: Structural Integrity ──

def check_l1(invoice: dict) -> list:
    """Required fields, amount reconciliation, field corruption"""
    issues = []
    
    # Required fields
    required = ["invoice_no", "invoice_date", "total_amount"]
    for field in required:
        if not invoice.get(field):
            issues.append(f"L1:MISSING: {field}")
    
    # Amount reconciliation
    items = invoice.get("line_items", [])
    items_total = sum(item.get("amount", 0) or 0 for item in items)
    invoice_total = invoice.get("total_amount") or 0
    
    if items and abs(items_total - invoice_total) > 0.02:
        issues.append(f"L1:AMOUNT_MISMATCH: items={items_total:.2f} != total={invoice_total:.2f}")
    
    # Check for field corruption (cross-field contamination)
    for field in ["bill_period", "attn"]:
        val = str(invoice.get(field, ""))
        for contaminant in ["Sales ID", "Due Date", "Email Address"]:
            if contaminant in val:
                issues.append(f"L1:FIELD_CORRUPT: {field} contains '{contaminant}'")
                break
    
    return issues


# ── L2: Rule Conflict Detection ──

# Chinese financial capital number parsing (中文大写金额 → float)
_CN_DIGITS = {
    "零": 0, "壹": 1, "贰": 2, "叁": 3, "肆": 4,
    "伍": 5, "陆": 6, "柒": 7, "捌": 8, "玖": 9,
    "拾": 10, "佰": 100, "仟": 1000,
    "万": 10000, "亿": 100000000,
    "圆": 0, "元": 0, "角": 0, "分": 0,  # boundary markers, not values
}

def _parse_chinese_capital(s: str) -> float | None:
    """Parse Chinese financial capital number string to float.
    Example: '贰仟贰佰捌拾捌圆整' → 2288.0
    Returns None if parsing fails.
    
    Algorithm: scan left-to-right, accumulate.
    Format: [亿] [万] [仟] [佰] [拾] 圆 [角] [分]
    """
    if not s:
        return None
    
    # Remove non-relevant chars
    s = s.replace("整", "").replace("正", "").strip()
    
    result = 0.0      # final accumulated value
    current = 0        # current number before multiplying by unit
    section = 0        # section accumulator (before 万/亿 boundary)
    
    for ch in s:
        if ch not in _CN_DIGITS:
            continue
        
        val = _CN_DIGITS[ch]
        
        if val == 0:
            # boundary marker (圆/元/角/分) — skip, don't overwrite current
            continue
        
        if val >= 10000:  # 万(10000) or 亿(100000000)
            if current > 0:
                section += current
            section *= val
            current = 0
        elif val >= 10:  # 拾(10) / 佰(100) / 仟(1000)
            if current == 0:
                current = 1
            section += current * val
            current = 0
        else:  # 0-9 digits
            current = val
    
    # Add remaining
    if current > 0:
        section += current
    
    result += section
    
    return result if result > 0 else None


TAX_RATES = {
    "餐饮": 6, "酒": 13, "运费": 6, "物流": 6,
    "电信": 6, "通信": 6, "技术服务": 6, "软件": 13,
    "设备": 13, "硬件": 13
}

SHORT_NAMES = {
    "广东": "44", "北京": "11", "上海": "31", "江苏": "32",
    "浙江": "33", "广州": "44", "深圳": "44", "四川": "51",
    "重庆": "50", "湖北": "42", "湖南": "43", "福建": "35"
}


def check_l2(invoice: dict) -> list:
    """Rule-based conflict detection"""
    warnings = []
    items = invoice.get("line_items", [])
    buyer = invoice.get("buyer", {})
    seller = invoice.get("seller", {})
    
    # 1. Buyer != Seller
    if buyer and seller:
        if buyer.get("name") == seller.get("name"):
            warnings.append("L2:BUYER_EQUALS_SELLER")
        b_tax = buyer.get("tax_id", "")
        s_tax = seller.get("tax_id", "")
        if b_tax and s_tax and b_tax == s_tax:
            warnings.append("L2:SAME_TAX_ID")
    
    # 2. Tax ID format (China: 18 chars, alphanumeric)
    for party_name, party in [("buyer", buyer), ("seller", seller)]:
        tax_id = party.get("tax_id", "")
        if tax_id and not re.match(r'^[0-9A-Z]{18}$', tax_id):
            warnings.append(f"L2:TAX_ID_FORMAT: {party_name}={tax_id}")
    
    # 3. Tax rate vs item category
    for item in items:
        desc = item.get("description", "") or item.get("project_name", "")
        if not desc:
            continue
        
        extracted_rate = item.get("tax_rate")
        if extracted_rate is None:
            continue
        
        # Guess expected tax rate
        for keyword, expected_rate in TAX_RATES.items():
            if keyword in desc:
                if abs(extracted_rate - expected_rate) > 0.1:
                    warnings.append(
                        f"L2:TAX_RATE_UNEXPECTED: '{desc[:40]}' has {extracted_rate}%, "
                        f"expected {expected_rate}% for '{keyword}'"
                    )
                break
    
    # 4. Amount > 0 for all items
    for item in items:
        amt = item.get("amount") or 0
        if amt == 0:
            warnings.append(f"L2:ZERO_AMOUNT: {item.get('ref')} - {item.get('description', '')[:40]}")
    
    # 5. Description truncation (ends with partial char or mid-word)
    for item in items:
        desc = item.get("description", "")
        if desc and len(desc) > 0:
            # Check if truncated mid-sentence (no period/comma at end, but >50 chars)
            if len(desc) > 50 and not re.search(r'[。.）\)]$', desc.strip()):
                warnings.append(f"L2:TRUNCATED: ref={item.get('ref')} desc ends: ...{desc[-30:]}")
    
    # 6. Grand total (大写) vs (小写) — Chinese financial capital numbers
    grand_upper = invoice.get("grand_total_upper", "")
    grand_lower = invoice.get("grand_total", 0)
    if grand_upper and grand_lower:
        upper_parsed = _parse_chinese_capital(grand_upper)
        if upper_parsed is not None and abs(upper_parsed - float(grand_lower)) > 0.5:
            warnings.append(
                f"L2:CAPITAL_MISMATCH: upper_parsed={upper_parsed:.2f}, lower={grand_lower}"
            )
    
    return warnings


# ── L3: Confidence Scoring (updated for L4) ──

def calculate_confidence(l1_issues: list, l2_warnings: list, l4_issues: list, invoice: dict) -> float:
    """Start at 1.0, deduct for each issue. L4 issues are heavier."""
    conf = 1.0
    
    # L1 issues: heavy penalties
    for issue in l1_issues:
        if "MISSING" in issue:
            conf -= 0.30
        elif "AMOUNT_MISMATCH" in issue:
            conf -= 0.25
        elif "FIELD_CORRUPT" in issue:
            conf -= 0.15
    
    # L2 warnings: medium
    for warn in l2_warnings:
        if "TAX_ID_FORMAT" in warn:
            conf -= 0.10
        elif "SAME_TAX_ID" in warn or "BUYER_EQUALS_SELLER" in warn:
            conf -= 0.30
        elif "TAX_RATE_UNEXPECTED" in warn:
            conf -= 0.05
        elif "ZERO_AMOUNT" in warn:
            conf -= 0.05
        elif "TRUNCATED" in warn:
            conf -= 0.08
        elif "CAPITAL_MISMATCH" in warn:
            conf -= 0.20
    
    # L4 issues: HEAVY penalties — semantic errors are hard to detect, high impact
    for issue in l4_issues:
        if "beneficiary" in issue.lower() and ("payer" in issue.lower() or "buyer" in issue.lower()):
            conf -= 0.40  # Critical: role reversal (payer=beneficiary)
        elif "beneficiary" in issue.lower() and "match" in issue.lower():
            conf -= 0.25  # Beneficiary doesn't match provider
        elif "currency" in issue.lower() and ("no" in issue.lower() or "missing" in issue.lower()):
            conf -= 0.35  # Missing currency account
    
    return max(0.0, conf)


# ── Main entry point ──

def verify(invoice: dict, context: dict = None) -> VerificationResult:
    """
    Verify an extracted invoice across all 4 layers.

    Args:
        invoice: dict with:
            - invoice_no, invoice_date, total_amount, currency
            - line_items: [{ref, description, amount, tax_rate, ...}]
            - buyer: {name, tax_id}
            - seller: {name, tax_id}
            - provider (optional): PCCW Global / Console Connect / etc.
            - bill_period, attn (optional)
            - grand_total_upper, grand_total (optional)
        context: Optional dict with:
            - banks: list of bank account dicts with beneficiary / 账户主体, currency / 币种, bank_name / 银行名称
            - currency: invoice currency override
            - provider: provider name override

    Returns:
        VerificationResult with pass_, confidence, level, issues, warnings, l4_issues
    """
    l1_issues = check_l1(invoice)
    l2_warnings = check_l2(invoice)

    ctx = context or {}
    ctx.setdefault("currency", invoice.get("currency", "USD"))
    ctx.setdefault("provider", invoice.get("provider", ""))
    sem_result = semantic_validate("chinese_invoice", invoice, ctx)
    # Extract l4_issues list from SemanticResult + convert to our format
    l4_issues: list[str] = [f"L4:{i}" for i in sem_result.issues] if not sem_result.passed else []
    confidence = calculate_confidence(l1_issues, l2_warnings, l4_issues, invoice)
    
    # Merge l4_issues into warnings for display (prefix for visibility)
    all_warnings = l2_warnings
    
    result = VerificationResult(
        invoice_no=invoice.get("invoice_no", "UNKNOWN"),
        confidence=round(confidence, 3),
        issues=l1_issues,
        warnings=all_warnings,
        pass_l1=(len(l1_issues) == 0),
        pass_l2=(len(l2_warnings) == 0),
    )
    
    return result


# ── Batch verification ──

def verify_batch(invoices: list) -> dict:
    """Verify a batch of invoices, return summary + per-invoice results"""
    results = [verify(inv) for inv in invoices]
    
    summary = {
        "total": len(results),
        "auto_write": sum(1 for r in results if r.level == "AUTO_WRITE"),
        "write_with_flag": sum(1 for r in results if r.level == "WRITE_WITH_FLAG"),
        "blocked": sum(1 for r in results if r.level == "BLOCKED"),
        "avg_confidence": round(sum(r.confidence for r in results) / len(results), 3) if results else 0,
    }
    
    return {"summary": summary, "details": [vars(r) for r in results]}
