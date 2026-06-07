#!/usr/bin/env python3
"""
Universal Semantic Validator (通用语义验证器)
==============================================

Replaces the invoice-only check_l4() in invoice_verifier.py with a scene-agnostic
3-layer semantic checking framework. Supports all recognition scenes: Invoice,
Logo, Topology, Document — plus easy extensibility for new scenes.

ARCHITECTURE:

  Layer A: Role Attribution (角色归因)
    - Are entities assigned to correct roles?
    - E.g.: payer ≠ payee, beneficiary matches provider, node labels correct

  Layer B: Context Coherence (上下文一致性)
    - Do fields agree with each other cross-context?
    - E.g.: invoice currency in bank currencies, color confidence vs brand claim

  Layer C: Domain Reasonableness (领域合理性)
    - Are domain-specific values plausible?
    - E.g.: tax rate by industry, industry color norms, port speed sanity

Each layer returns a list of human-readable issue strings prefixed with
"[role]", "[coherence]", or "[reasonableness]".

Usage:
    from semantic_validator import validate, SemanticResult

    result = validate("chinese_invoice", data, context)
    if not result.passed:
        for issue in result.issues:
            print(issue)

    # Or use individual validators directly:
    from semantic_validator import SCENE_VALIDATORS
    validator = SCENE_VALIDATORS["chinese_invoice"]()
    result = validator.validate(data, context)

Importable by both invoice_verifier.py and recognition_pipeline.py.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Type


# ═══════════════════════════════════════════════════════════════
# Data Structures
# ═══════════════════════════════════════════════════════════════

@dataclass
class SemanticResult:
    """Result of semantic validation across all 3 layers.

    Attributes:
        passed: True if no issues found in any layer.
        issues: Consolidated list of all issues (role + coherence + reasonableness).
        layer_scores: Dict mapping layer name to number of issues (0 = clean).
            Keys: "role", "coherence", "reasonableness".
    """
    passed: bool = True
    issues: List[str] = field(default_factory=list)
    layer_scores: Dict[str, int] = field(default_factory=lambda: {
        "role": 0,
        "coherence": 0,
        "reasonableness": 0,
    })

    def __post_init__(self):
        if self.issues:
            self.passed = False


# ═══════════════════════════════════════════════════════════════
# Base Abstract Validator
# ═══════════════════════════════════════════════════════════════

class BaseSceneValidator(ABC):
    """Abstract base class for all scene-specific semantic validators.

    Subclasses implement three layer methods:
        - check_role(data, context)  → Layer A
        - check_coherence(data, context)  → Layer B
        - check_reasonableness(data, context)  → Layer C

    Each returns a list of issue strings prefixed with the layer tag.
    Validators NEVER modify data — they only return issues.
    """

    scene_name: str = "base"

    def validate(self, data: dict, context: Optional[dict] = None) -> SemanticResult:
        """Run all 3 layers and return a consolidated SemanticResult."""
        ctx = context or {}

        role_issues = self.check_role(data, ctx)
        coherence_issues = self.check_coherence(data, ctx)
        reasonableness_issues = self.check_reasonableness(data, ctx)

        all_issues = role_issues + coherence_issues + reasonableness_issues

        return SemanticResult(
            passed=(len(all_issues) == 0),
            issues=all_issues,
            layer_scores={
                "role": len(role_issues),
                "coherence": len(coherence_issues),
                "reasonableness": len(reasonableness_issues),
            },
        )

    @abstractmethod
    def check_role(self, data: dict, context: dict) -> List[str]:
        """Layer A: Role Attribution — are entities assigned correctly?"""

    @abstractmethod
    def check_coherence(self, data: dict, context: dict) -> List[str]:
        """Layer B: Context Coherence — do fields agree cross-context?"""

    @abstractmethod
    def check_reasonableness(self, data: dict, context: dict) -> List[str]:
        """Layer C: Domain Reasonableness — are domain values plausible?"""


# ═══════════════════════════════════════════════════════════════
# Concrete Validators
# ═══════════════════════════════════════════════════════════════

# ── Helpers shared across validators ──

def _normalize(s: str) -> str:
    """Lowercase, strip whitespace, collapse spaces, remove commas."""
    if not s:
        return ""
    return s.lower().replace(" ", "").replace(",", "").replace("，", "")


def _tag(issue: str, layer: str) -> str:
    """Ensure issue string has the correct layer tag prefix."""
    prefix = f"[{layer}]"
    if issue.startswith(prefix):
        return issue
    return f"{prefix} {issue}"


# ── Invoice Semantics ─────────────────────────────────────────

# Known provider-bank relationship mapping (extensible)
_PROVIDER_BANK_MAP: Dict[str, List[str]] = {
    "pccw": ["pccw", "consoleconnect", "console connect"],
    "consoleconnect": ["pccw", "consoleconnect", "console connect"],
    "console connect": ["pccw", "consoleconnect", "console connect"],
}

# Tax rate norms by industry keyword
_TAX_RATE_NORMS: Dict[str, float] = {
    "餐饮": 6, "酒": 13, "运费": 6, "物流": 6,
    "电信": 6, "通信": 6, "技术服务": 6, "软件": 13,
    "设备": 13, "硬件": 13, "咨询": 6, "租赁": 13,
    "建筑": 9, "不动产": 9, "金融": 6, "保险": 6,
    "住宿": 6, "旅游": 6, "广告": 6, "设计": 6,
}


class InvoiceSemantics(BaseSceneValidator):
    """Semantic validator for invoice scenes (chinese_invoice, circuit_invoice)."""

    scene_name = "invoice"

    # ── Layer A: Role Attribution ──

    def check_role(self, data: dict, context: dict) -> List[str]:
        """Check payer/payee role correctness.

        Rules:
          1. Bank beneficiary must NOT be the buyer (payer).
          2. Bank beneficiary should match known provider if provider is specified.
        """
        issues: List[str] = []

        buyer = data.get("buyer", {}) or {}
        seller = data.get("seller", {}) or {}
        provider = data.get("provider", "")
        extracted_banks = context.get("extracted_banks") or context.get("banks") or []

        buyer_name = buyer.get("name", "")

        # Rule A1: beneficiary != buyer (payer)
        if extracted_banks and buyer_name:
            for bank in extracted_banks:
                beneficiary = (
                    bank.get("beneficiary", "") or
                    bank.get("账户主体", "")
                )
                if not beneficiary:
                    continue
                b1 = _normalize(beneficiary)
                b2 = _normalize(buyer_name)
                if b1 and b2 and (b1 in b2 or b2 in b1):
                    msg = (
                        f"Bank beneficiary '{beneficiary}' appears to be the invoice "
                        f"buyer/payer '{buyer_name}'. Beneficiary should be the payee "
                        f"(service provider), not the payer."
                    )
                    issues.append(_tag(msg, "role"))
                    break  # one match is enough

        # Rule A2: beneficiary should match known provider
        if extracted_banks and provider:
            p_norm = _normalize(provider)
            for bank in extracted_banks:
                beneficiary = (
                    bank.get("beneficiary", "") or
                    bank.get("账户主体", "")
                )
                if not beneficiary:
                    continue
                b_norm = _normalize(beneficiary)

                # Check known mappings
                known_match = False
                for key, aliases in _PROVIDER_BANK_MAP.items():
                    if key in p_norm:
                        if any(a in b_norm for a in aliases):
                            known_match = True
                            break

                if not known_match:
                    msg = (
                        f"Bank beneficiary '{beneficiary}' doesn't match known "
                        f"provider '{provider}'. Verify this is the correct payment "
                        f"destination."
                    )
                    issues.append(_tag(msg, "role"))

        return issues

    def _normalize_banks(self, banks):
        normalized = []
        for b in (banks or []):
            nb = {
                "beneficiary": b.get("beneficiary") or b.get("Beneficiary", "") or b.get("账户主体", ""),
                "currency": b.get("currency") or b.get("Currency", "") or b.get("币种", ""),
            }
            if nb["beneficiary"]:
                normalized.append(nb)
        return normalized

    # ── Layer B: Context Coherence ──

    def check_coherence(self, data: dict, context: dict) -> List[str]:
        """Cross-field consistency checks.

        Rules:
          0. Bank information is MANDATORY for invoices — BLOCK without it.
          1. Invoice currency must be in bank available currencies.
          2. Line item sum must equal total_amount.
        """
        issues: List[str] = []

        extracted_banks = self._normalize_banks(context.get("extracted_banks") or context.get("banks") or [])
        currency = data.get("currency", "USD")

        # Rule B0: Bank info is MANDATORY for invoices — BLOCK without it
        if not extracted_banks:
            issues.append(
                "[coherence] No bank/payment information extracted. "
                "Cannot verify payment destination. "
                "Check if bank details are embedded in images or in a separate page."
            )
            return issues  # Short-circuit — can't check further without banks

        # Rule B1: currency coverage
        bank_currencies: set[str] = set()
        for bank in extracted_banks:
            curr = bank.get("currency", "") or bank.get("币种", "")
            if curr:
                bank_currencies.add(curr.upper())

        invoice_currency = (currency or "USD").upper()
        if invoice_currency not in bank_currencies:
            msg = (
                f"Invoice currency is {invoice_currency} but no "
                f"{invoice_currency} bank account found. Available: "
                f"{sorted(bank_currencies)}. Check for separate bank info page."
            )
            issues.append(_tag(msg, "coherence"))

        # Rule B2: line items sum vs total
        items = data.get("line_items", [])
        if items:
            items_total = sum(
                item.get("amount", 0) or 0 for item in items
            )
            invoice_total = data.get("total_amount") or 0
            if abs(items_total - invoice_total) > 0.02:
                msg = (
                    f"Line items sum ({items_total:.2f}) ≠ total_amount "
                    f"({invoice_total:.2f}). Possible field duplication or "
                    f"extraction error."
                )
                issues.append(_tag(msg, "coherence"))

        return issues

    # ── Layer C: Domain Reasonableness ──

    def check_reasonableness(self, data: dict, context: dict) -> List[str]:
        """Domain-specific plausibility checks.

        Rules:
          1. Tax rate sanity per industry keyword.
        """
        issues: List[str] = []

        items = data.get("line_items", [])

        for item in items:
            desc = item.get("description", "") or item.get("project_name", "")
            if not desc:
                continue

            extracted_rate = item.get("tax_rate")
            if extracted_rate is None:
                continue

            for keyword, expected_rate in _TAX_RATE_NORMS.items():
                if keyword in desc:
                    if abs(extracted_rate - expected_rate) > 0.1:
                        msg = (
                            f"'{desc[:40]}' has tax rate {extracted_rate}%, "
                            f"expected {expected_rate}% for '{keyword}' "
                            f"(industry norm)."
                        )
                        issues.append(_tag(msg, "reasonableness"))
                    break

        return issues


# ── Logo Semantics ────────────────────────────────────────────

# Industry color norms: rough expectations
_INDUSTRY_COLOR_NORMS: Dict[str, List[str]] = {
    "coffee": ["brown", "dark brown", "tan", "cream", "beige"],
    "telecom": ["blue", "dark blue", "cyan", "white"],
    "tech": ["blue", "gray", "white", "black"],
    "finance": ["dark blue", "navy", "gold", "green"],
    "retail": ["red", "yellow", "white"],
    "healthcare": ["blue", "green", "white"],
    "food": ["red", "yellow", "orange", "green", "brown"],
    "automotive": ["silver", "black", "red", "blue"],
    "energy": ["green", "yellow", "blue"],
}

# Coarse hex → color name mapping for norm checking
_HEX_TO_COLOR_GROUP: Dict[str, str] = {
    "red": "red", "crimson": "red", "maroon": "red", "scarlet": "red",
    "blue": "blue", "navy": "blue", "azure": "blue", "cyan": "blue",
    "green": "green", "lime": "green", "emerald": "green", "teal": "green",
    "yellow": "yellow", "gold": "yellow", "amber": "yellow", "orange": "yellow",
    "brown": "brown", "tan": "brown", "beige": "brown", "cream": "brown",
    "black": "black", "white": "white", "gray": "gray", "silver": "gray",
    "purple": "purple", "violet": "purple", "pink": "red",
}


def _dominant_color_matches_industry(
    color_name: str, industry: str
) -> bool:
    """Check if a dominant color matches industry norms."""
    group = _HEX_TO_COLOR_GROUP.get(color_name.lower(), color_name.lower())
    expected = _INDUSTRY_COLOR_NORMS.get(industry.lower(), [])
    if not expected:
        return True  # no norms known → no issue
    for exp_color in expected:
        exp_group = _HEX_TO_COLOR_GROUP.get(exp_color, exp_color)
        if group == exp_group:
            return True
    return False


class LogoSemantics(BaseSceneValidator):
    """Semantic validator for brand logo scenes."""

    scene_name = "brand_logo"

    # ── Layer A: Role Attribution ──

    def check_role(self, data: dict, context: dict) -> List[str]:
        """Check if visual brand identity matches OCR text claim.

        Rule: If dominant_color suggests brand A but OCR text says brand B, flag.
        """
        issues: List[str] = []

        color_data = context.get("color_data") or context.get("color_pipeline_result") or {}
        ocr_results = context.get("ocr_results") or context.get("ocr_text") or ""
        brand_ssot = data.get("brand_name") or data.get("brand_ssot_match", "")

        dominant_color = color_data.get("dominant_color", "") or color_data.get(
            "primary_color", ""
        )

        if dominant_color and ocr_results:
            # Extract brand name from OCR text
            ocr_brand = self._extract_brand_from_ocr(ocr_results)

            if ocr_brand and brand_ssot and ocr_brand.lower() != brand_ssot.lower():
                msg = (
                    f"Visual dominant color suggests '{dominant_color}' brand "
                    f"(SSOT: '{brand_ssot}'), but OCR text shows '{ocr_brand}'. "
                    f"Possible brand label mismatch or co-branding."
                )
                issues.append(_tag(msg, "role"))

        return issues

    # ── Layer B: Context Coherence ──

    def check_coherence(self, data: dict, context: dict) -> List[str]:
        """Check if confidence is sufficient for claimed brand.

        Rule: If color_confidence < 0.7 but brand is claimed, warn.
        """
        issues: List[str] = []

        color_data = context.get("color_data") or context.get("color_pipeline_result") or {}
        brand_claimed = data.get("brand_name") or data.get("brand_ssot_match", "")

        if brand_claimed:
            color_conf = color_data.get("color_confidence", 1.0)
            if color_conf < 0.7:
                msg = (
                    f"Brand '{brand_claimed}' claimed but color confidence is "
                    f"only {color_conf:.2f}. Visual color match is weak — verify "
                    f"manually if the logo identification is correct."
                )
                issues.append(_tag(msg, "coherence"))

        return issues

    # ── Layer C: Domain Reasonableness ──

    def check_reasonableness(self, data: dict, context: dict) -> List[str]:
        """Check if logo colors are plausible for the industry.

        Rule: Industry color norms — coffee brands rarely blue, telecom often blue.
        """
        issues: List[str] = []

        color_data = context.get("color_data") or context.get("color_pipeline_result") or {}
        industry = data.get("industry", "") or context.get("industry", "")

        if not industry:
            return issues

        dominant_colors = color_data.get("dominant_colors", [])
        if not dominant_colors:
            # Try single dominant_color field
            dc = color_data.get("dominant_color", "")
            if dc:
                dominant_colors = [dc]

        for dc_entry in dominant_colors:
            if isinstance(dc_entry, dict):
                color_name = dc_entry.get("name", "") or dc_entry.get("label", "")
            else:
                color_name = str(dc_entry)

            if color_name and not _dominant_color_matches_industry(color_name, industry):
                expected_list = _INDUSTRY_COLOR_NORMS.get(industry.lower(), [])
                msg = (
                    f"Logo dominant color '{color_name}' is unusual for "
                    f"'{industry}' industry. Expected colors: {expected_list}. "
                    f"Verify this logo belongs to the stated industry."
                )
                issues.append(_tag(msg, "reasonableness"))
                break  # one warning per logo is sufficient

        return issues

    @staticmethod
    def _extract_brand_from_ocr(ocr_results) -> str:
        """Extract a likely brand name from OCR text."""
        if isinstance(ocr_results, str):
            text = ocr_results
        elif isinstance(ocr_results, dict):
            text = ocr_results.get("text", "") or ocr_results.get("full_text", "")
        elif isinstance(ocr_results, list):
            text = " ".join(
                item.get("text", "") if isinstance(item, dict) else str(item)
                for item in ocr_results
            )
        else:
            return ""

        # Simple heuristic: take the longest word that looks like a company name
        words = re.findall(r'[A-Za-z\u4e00-\u9fff]{3,}', text)
        if not words:
            return ""
        # Return the longest candidate (brands tend to be longer words)
        return max(words, key=len)


# ── Topology Semantics ────────────────────────────────────────

class TopologySemantics(BaseSceneValidator):
    """Semantic validator for topology/network diagram scenes."""

    scene_name = "topology_diagram"

    # ── Layer A: Role Attribution ──

    def check_role(self, data: dict, context: dict) -> List[str]:
        """Check node label/type consistency.

        Rule: Nodes labeled as 'cloud' should be cloud-shaped, not mislabeled.
        """
        issues: List[str] = []

        nodes = data.get("nodes", []) or data.get("elements", [])
        if not nodes:
            ndata = context.get("topology_data", {})
            nodes = ndata.get("nodes", [])

        for node in nodes:
            if not isinstance(node, dict):
                continue

            label = node.get("label", "") or node.get("name", "")
            node_type = node.get("type", "") or node.get("shape", "")

            if not label or not node_type:
                continue

            # Check if label describes a cloud but shape isn't cloud
            label_lower = label.lower()
            if "cloud" in label_lower and node_type not in ("cloud", "cloud_shape"):
                issues.append(_tag(
                    f"Node '{label}' is labeled as cloud but detected type is "
                    f"'{node_type}'. Check if the shape was misclassified.",
                    "role",
                ))

            # Check if label describes a server but shape looks like a cloud
            if "server" in label_lower and node_type == "cloud":
                issues.append(_tag(
                    f"Node '{label}' is labeled as server but detected type is "
                    f"'cloud'. Possible shape-label mismatch.",
                    "role",
                ))

        return issues

    # ── Layer B: Context Coherence ──

    def check_coherence(self, data: dict, context: dict) -> List[str]:
        """Structural coherence checks.

        Rules:
          1. Edge count sanity: many nodes but few edges → disconnected graph.
          2. Duplicate node names → possible extraction error.
        """
        issues: List[str] = []

        nodes = data.get("nodes", []) or data.get("elements", [])
        if not nodes:
            ndata = context.get("topology_data", {})
            nodes = ndata.get("nodes", [])

        edges = data.get("edges", []) or data.get("connections", [])
        if not edges:
            ndata = context.get("topology_data", {})
            edges = ndata.get("edges", []) or ndata.get("connections", [])

        # Rule B1: edge count vs node count
        node_count = len(nodes)
        edge_count = len(edges)

        if node_count >= 4 and edge_count <= node_count * 0.5:
            issues.append(_tag(
                f"Disconnected graph: {node_count} nodes but only {edge_count} "
                f"edges detected. Possible missing connections or under-detection.",
                "coherence",
            ))

        # Rule B2: duplicate node names
        seen_labels: Dict[str, int] = {}
        for node in nodes:
            if not isinstance(node, dict):
                continue
            label = node.get("label", "") or node.get("name", "")
            if label:
                seen_labels[label] = seen_labels.get(label, 0) + 1

        for lbl, count in seen_labels.items():
            if count > 1:
                issues.append(_tag(
                    f"Duplicate node label '{lbl}' appears {count} times. "
                    f"Could be a duplicate detection or multiple instances of "
                    f"the same device type.",
                    "coherence",
                ))
                break  # one warning is enough for the pattern

        return issues

    # ── Layer C: Domain Reasonableness ──

    def check_reasonableness(self, data: dict, context: dict) -> List[str]:
        """Network domain sanity checks.

        Rules:
          1. Port speed vs claimed throughput sanity.
          2. Common network labeling patterns.
        """
        issues: List[str] = []

        nodes = data.get("nodes", []) or data.get("elements", [])
        if not nodes:
            ndata = context.get("topology_data", {})
            nodes = ndata.get("nodes", [])

        edges = data.get("edges", []) or data.get("connections", [])
        if not edges:
            ndata = context.get("topology_data", {})
            edges = ndata.get("edges", []) or ndata.get("connections", [])

        # Rule C1: port speed vs throughput sanity
        for edge in (edges if isinstance(edges, list) else []):
            if not isinstance(edge, dict):
                continue
            throughput = edge.get("throughput", "") or edge.get("speed", "") or edge.get("bandwidth", "")
            if throughput:
                extracted = self._parse_bandwidth(str(throughput))
                if extracted:
                    value, unit = extracted
                    # Common port speeds and their expected string representations
                    normalized = self._normalize_speed(value, unit)
                    if normalized and not self._is_valid_port_speed(normalized):
                        issues.append(_tag(
                            f"Unusual port speed '{throughput}' (parsed as {normalized}). "
                            f"Common port speeds: 1G, 10G, 25G, 40G, 100G, 400G. "
                            f"Verify this is correct.",
                            "reasonableness",
                        ))

        # Rule C2: check for common labeling patterns
        for node in (nodes if isinstance(nodes, list) else []):
            if not isinstance(node, dict):
                continue
            label = node.get("label", "") or node.get("name", "")
            if any(term in label.lower() for term in ["untitled", "unknown", "???", "unlabeled"]):
                issues.append(_tag(
                    f"Node with label '{label}' appears to have a placeholder or "
                    f"unparsed name. The OCR may have failed for this element.",
                    "reasonableness",
                ))
                break  # one is enough

        return issues

    @staticmethod
    def _parse_bandwidth(s: str) -> Optional[tuple]:
        """Parse a bandwidth string like '10G', '100Mbps', '1Gbps' into (value, unit)."""
        m = re.match(r'(\d+(?:\.\d+)?)\s*(G|M|T|K)(?:bps|bit|b)?', s, re.IGNORECASE)
        if m:
            return float(m.group(1)), m.group(2).upper()
        return None

    @staticmethod
    def _normalize_speed(value: float, unit: str) -> Optional[str]:
        """Normalize to a standard Gbps/Mbps format."""
        if unit == "T":
            value = value * 1000
            unit = "G"
        if unit == "K":
            value = value / 1000
            unit = "M"
        if unit == "M":
            if value >= 1000:
                value = value / 1000
                unit = "G"
            else:
                return f"{int(value)}M"
        if unit == "G":
            if value < 1:
                value = value * 1000
                return f"{int(value)}M"
            return f"{int(value)}G"
        return None

    @staticmethod
    def _is_valid_port_speed(normalized: str) -> bool:
        """Check if the normalized speed is a common port speed."""
        common_speeds = {
            "10M", "100M", "1G", "2G", "2.5G", "5G", "10G",
            "25G", "40G", "50G", "100G", "200G", "400G", "800G",
        }
        # Also match with decimals like "0.1G" → 100M etc.
        if normalized in common_speeds:
            return True
        # Check if it could be a valid fractional that maps to a common speed
        m = re.match(r'(\d+)(G|M)', normalized)
        if m:
            val = int(m.group(1))
            unit = m.group(2)
            if unit == "M" and val in {10, 100, 1000}:
                return True
            if unit == "G" and val in {1, 2, 4, 5, 10, 25, 40, 50, 100, 200, 400, 800}:
                return True
        return False


# ── Document Semantics (Fallback / General) ──────────────────

class DocumentSemantics(BaseSceneValidator):
    """Fallback semantic validator for general documents.

    Layer A: minimal — check document type matches extracted fields.
    Layer B: text extraction completeness.
    Layer C: none by default.
    """

    scene_name = "general_document"

    # ── Layer A: Role Attribution (minimal) ──

    def check_role(self, data: dict, context: dict) -> List[str]:
        """Check if document type label matches extracted field patterns."""
        issues: List[str] = []

        doc_type = data.get("document_type", "") or data.get("doc_type", "")
        extracted = data.get("extracted", {}) or data

        # Generic check: if doc_type is "report" but data looks like a form
        if doc_type == "report":
            form_fields = extracted.get("form_fields", []) or extracted.get("fields", [])
            if form_fields and len(form_fields) > 10:
                issues.append(_tag(
                    f"Document classified as '{doc_type}' but contains "
                    f"{len(form_fields)} form fields — it may be a form, not a report.",
                    "role",
                ))

        return issues

    # ── Layer B: Context Coherence ──

    def check_coherence(self, data: dict, context: dict) -> List[str]:
        """Check text extraction completeness.

        Rules:
          1. Extracted text must not be empty.
          2. Extracted text should not end mid-word.
        """
        issues: List[str] = []

        ocr_text = (
            data.get("raw_text", "") or
            data.get("full_text", "") or
            context.get("ocr_text", "") or
            context.get("ocr_results", "")
        )

        if isinstance(ocr_text, dict):
            ocr_text = ocr_text.get("text", "") or ocr_text.get("full_text", "")
        if isinstance(ocr_text, list):
            ocr_text = " ".join(
                item.get("text", "") if isinstance(item, dict) else str(item)
                for item in ocr_text
            )

        if not ocr_text or not ocr_text.strip():
            issues.append(_tag(
                "No text extracted from document. Possible blank page, "
                "image-only content, or OCR engine failure.",
                "coherence",
            ))
            return issues

        # Check for mid-word truncation at end
        text_stripped = ocr_text.strip()
        last_token = text_stripped.rsplit(maxsplit=1)[-1] if text_stripped else ""
        if last_token and len(last_token) > 2 and not re.search(r'[。.!?»"\'\)\]]$', last_token):
            # Check if there are at least 200 chars and it ends mid-word
            if len(text_stripped) > 200 and not re.search(r'[\s,.;:!?]$', last_token):
                issues.append(_tag(
                    f"Text appears truncated — ends with '{last_token[-20:]}'. "
                    f"Full page may not have been processed.",
                    "coherence",
                ))

        return issues

    # ── Layer C: Domain Reasonableness ──

    def check_reasonableness(self, data: dict, context: dict) -> List[str]:
        """No domain-specific checks by default for general documents."""
        return []


# ═══════════════════════════════════════════════════════════════
# Registry & Convenience API
# ═══════════════════════════════════════════════════════════════

# Scene → Validator class mapping. Easy to extend: add new class + map it here.
SCENE_VALIDATORS: Dict[str, Type[BaseSceneValidator]] = {
    "chinese_invoice": InvoiceSemantics,
    "circuit_invoice": InvoiceSemantics,
    "brand_logo": LogoSemantics,
    "topology_diagram": TopologySemantics,
    "general_document": DocumentSemantics,
}


def validate(
    scene: str,
    data: dict,
    context: Optional[dict] = None,
) -> SemanticResult:
    """Route to the correct scene validator and return aggregated result.

    Args:
        scene: One of the registered scene names (e.g. "chinese_invoice",
               "brand_logo", "topology_diagram", "general_document").
        data: Extracted data dict from the scene extractor.
        context: Cross-extractor context dict carrying auxiliary data:
            - extracted_banks / banks: bank account info
            - ocr_results / ocr_text: raw OCR output
            - color_data / color_pipeline_result: color analysis
            - topology_data: raw topology detection results
            - industry: industry classification for context

    Returns:
        SemanticResult with passed, issues, and layer_scores.

    Example:
        >>> result = validate("chinese_invoice", invoice_data, {
        ...     "extracted_banks": bank_data,
        ...     "ocr_text": "发票号码: 12345678 ..."
        ... })
        >>> result.passed
        False
        >>> result.layer_scores
        {'role': 1, 'coherence': 0, 'reasonableness': 0}
    """
    validator_cls = SCENE_VALIDATORS.get(scene)
    if validator_cls is None:
        # Fallback to DocumentSemantics for unknown scenes
        validator_cls = DocumentSemantics

    validator = validator_cls()
    return validator.validate(data, context)


# ═══════════════════════════════════════════════════════════════
# Backward-compatible check_l4() replacement
# ═══════════════════════════════════════════════════════════════

def check_l4(
    invoice: dict,
    extracted_banks: Optional[List[dict]] = None,
) -> List[str]:
    """Drop-in replacement for invoice_verifier.check_l4().

    Delegates to InvoiceSemantics validator under the hood.
    Returns a flat list of issue strings (same signature as the old check_l4).

    Args:
        invoice: Extracted invoice dict.
        extracted_banks: List of bank account dicts.

    Returns:
        List of issue strings (equivalent to old L4 issues).

    Example:
        >>> from semantic_validator import check_l4
        >>> issues = check_l4(invoice_data, bank_data)
        >>> # Same API as invoice_verifier.check_l4()
    """
    context = {"extracted_banks": extracted_banks or []}
    validator = InvoiceSemantics()
    result = validator.validate(invoice, context)
    # Map layer tags to old-style "L4:" prefix for backward compat
    mapped = []
    for issue in result.issues:
        for layer in ("role", "coherence", "reasonableness"):
            if issue.startswith(f"[{layer}]"):
                mapped.append(issue.replace(f"[{layer}]", "L4:", 1))
                break
        else:
            mapped.append(f"L4: {issue}")
    return mapped


# ═══════════════════════════════════════════════════════════════
# Convenience: direct scene-specific validation
# ═══════════════════════════════════════════════════════════════

def validate_invoice(
    data: dict,
    banks: Optional[List[dict]] = None,
    ocr_text: Optional[str] = None,
) -> SemanticResult:
    """Shortcut for invoice validation."""
    return validate("chinese_invoice", data, {
        "extracted_banks": banks or [],
        "ocr_text": ocr_text or "",
    })


def validate_logo(
    data: dict,
    color_data: Optional[dict] = None,
    ocr_results: Optional[str] = None,
    industry: Optional[str] = None,
) -> SemanticResult:
    """Shortcut for logo validation."""
    return validate("brand_logo", data, {
        "color_data": color_data or {},
        "ocr_results": ocr_results or "",
        "industry": industry or "",
    })


def validate_topology(
    data: dict,
    topology_data: Optional[dict] = None,
) -> SemanticResult:
    """Shortcut for topology validation."""
    return validate("topology_diagram", data, {
        "topology_data": topology_data or {},
    })


# ═══════════════════════════════════════════════════════════════
# Self-test
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # Quick smoke tests
    print("=== Semantic Validator Smoke Tests ===\n")

    # Test 1: Invoice — payer as beneficiary
    inv_data = {
        "invoice_no": "INV-001",
        "currency": "USD",
        "total_amount": 500.00,
        "buyer": {"name": "Test Buyer Inc"},
        "seller": {"name": "Test Seller Ltd"},
        "line_items": [
            {"description": "技术服务费", "amount": 500.00, "tax_rate": 6},
        ],
    }
    banks = [
        {"beneficiary": "Test Buyer Inc", "currency": "USD", "bank_name": "Test Bank"},
    ]
    result = validate("chinese_invoice", inv_data, {"extracted_banks": banks})
    print(f"Test 1 — Invoice payer-as-beneficiary: passed={result.passed}")
    print(f"  Issues: {result.issues}")
    print(f"  Layer scores: {result.layer_scores}")
    print()

    # Test 2: Logo — unusual color for industry
    logo_data = {"brand_name": "BlueCoffee Co"}
    color_data = {
        "dominant_color": "blue",
        "dominant_colors": [{"name": "blue", "ratio": 0.65}],
        "color_confidence": 0.9,
    }
    result = validate("brand_logo", logo_data, {
        "color_data": color_data,
        "ocr_results": "BlueCoffee Co",
        "industry": "coffee",
    })
    print(f"Test 2 — Logo unusual color: passed={result.passed}")
    print(f"  Issues: {result.issues}")
    print(f"  Layer scores: {result.layer_scores}")
    print()

    # Test 3: Topology — disconnected graph
    topo_data = {
        "nodes": [
            {"label": "Router-1", "type": "rectangle"},
            {"label": "Router-2", "type": "rectangle"},
            {"label": "Router-3", "type": "rectangle"},
            {"label": "Cloud Gateway", "type": "cloud"},
            {"label": "Server-A", "type": "rectangle"},
        ],
        "edges": [
            {"from": "Router-1", "to": "Router-2"},
        ],
    }
    result = validate("topology_diagram", topo_data)
    print(f"Test 3 — Topology disconnected: passed={result.passed}")
    print(f"  Issues: {result.issues}")
    print(f"  Layer scores: {result.layer_scores}")
    print()

    # Test 4: General document — empty text
    result = validate("general_document", {}, {"ocr_text": ""})
    print(f"Test 4 — Document empty text: passed={result.passed}")
    print(f"  Issues: {result.issues}")
    print(f"  Layer scores: {result.layer_scores}")
    print()

    # Test 5: Backward-compatible check_l4()
    l4_issues = check_l4(inv_data, banks)
    print(f"Test 5 — check_l4 compat: {len(l4_issues)} issues")
    for iss in l4_issues:
        print(f"  {iss}")
    print()

    # Test 6: Direct validator class use
    inv_val = InvoiceSemantics()
    direct_result = inv_val.validate(inv_data, {"extracted_banks": []})
    print(f"Test 6 — InvoiceSemantics direct: passed={direct_result.passed}")
    print(f"  Layer scores: {direct_result.layer_scores}")
    print()

    print("=== All smoke tests complete ===")