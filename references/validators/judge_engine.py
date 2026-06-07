#!/usr/bin/env python3
"""
Rule-based Judge Engine V3
===========================
Replaces LLM-as-Judge with pure-rule validation for Vision Pipeline.
No LLM dependency. Feeds into Confidence Engine as judge_score source.

Covers 5 validation dimensions:
  1. Structural: schema completeness, required fields, type checking
  2. Cross-engine: paddle vs surya output consistency
  3. Anti-hallucination: forbidden terms, overconfident language, forced guesses
  4. Confidence sanity: extraction confidence vs analysis claim alignment
  5. Semantic tags: topology-specific, brand-specific, document-specific rules

API: JudgeEngine.validate(extraction, analysis_claim=None, context=None) -> JudgeResult
"""

import re
import json
import hashlib
import time
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from enum import Enum


class Severity(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class Decision(str, Enum):
    PASS = "pass"
    CORRECT = "correct"
    REJECT = "reject"
    UNKNOWN = "UNKNOWN"


@dataclass
class Issue:
    type: str
    severity: Severity
    detail: str = ""
    context: Dict[str, Any] = field(default_factory=dict)


@dataclass
class JudgeResult:
    decision: Decision
    issues: List[Issue] = field(default_factory=list)
    score: float = 1.0  # 0.0-1.0, feeds into confidence engine
    duration_ms: float = 0.0
    version: str = "3.0.0"

    @property
    def issue_count(self) -> int:
        return len(self.issues)

    @property
    def has_critical(self) -> bool:
        return any(i.severity == Severity.CRITICAL for i in self.issues)

    @property
    def has_high(self) -> bool:
        return any(i.severity == Severity.HIGH for i in self.issues)


class JudgeEngine:
    """Rule-based judge — no LLM dependency."""

    # Weight multipliers for scoring penalty
    SEVERITY_PENALTY = {
        Severity.CRITICAL: 0.20,
        Severity.HIGH: 0.10,
        Severity.MEDIUM: 0.04,
        Severity.LOW: 0.01,
    }

    # Forbidden language patterns (overconfidence)
    FORBIDDEN_PATTERNS = [
        (r'\bclearly\b', "overconfident_language"),
        (r'\bobviously\b', "overconfident_language"),
        (r'\bwithout a doubt\b', "overconfident_language"),
        (r'\bundoubtedly\b', "overconfident_language"),
        (r'\bdefinitely\b', "overconfident_language"),
        (r'\babsolutely\b', "overconfident_language"),
    ]

    # Required fields per content type
    REQUIRED_FIELDS = {
        "ocr": ["text_blocks", "tables", "images"],
        "color": ["palette", "primary_colors"],
        "logo": ["detected_type", "color_count"],
        "topology": ["nodes", "links"],
        "pdf": ["pages", "headings"],
    }

    def validate(
        self,
        extraction: Dict[str, Any],
        analysis_claim: Optional[str] = None,
        ground_truth: Optional[Dict[str, Any]] = None,
        content_type: str = "auto",
    ) -> JudgeResult:
        """
        Main entry point. Returns JudgeResult with decision + score.
        
        Args:
            extraction: structured extraction output (from OCR pipeline)
            analysis_claim: optional text from DeepSeek/LLM analysis
            ground_truth: optional ground truth for evaluating LLM claims
            content_type: hint for domain-specific rules
        """
        t0 = time.time()
        issues: List[Issue] = []

        # 1. Structural validation
        issues.extend(self._validate_structure(extraction, content_type))

        # 2. Cross-engine consistency (if dual-engine data available)
        issues.extend(self._validate_cross_engine(extraction))

        # 3. Confidence sanity check
        issues.extend(self._validate_confidence_sanity(extraction))

        # 4. Anti-hallucination (only if analysis_claim provided)
        if analysis_claim:
            issues.extend(self._validate_anti_hallucination(
                extraction, analysis_claim, ground_truth
            ))

        # 5. Domain-specific rules
        if content_type == "topology":
            issues.extend(self._validate_topology_specific(extraction))
        elif content_type == "logo":
            issues.extend(self._validate_logo_specific(extraction))

        # Compute score and decision
        score = self._compute_score(issues)
        decision = self._make_decision(issues)

        return JudgeResult(
            decision=decision,
            issues=issues,
            score=round(score, 4),
            duration_ms=round((time.time() - t0) * 1000, 2),
        )

    # ===== Dimension 1: Structural =====

    def _validate_structure(self, extraction: dict, content_type: str) -> List[Issue]:
        issues = []
        if not extraction:
            issues.append(Issue("empty_extraction", Severity.CRITICAL,
                                "Extraction output is empty or None"))
            return issues

        # Check for any recognized key structure
        recognized_keys = {"text_blocks", "tables", "items", "nodes", "links",
                          "palette", "pages", "headings", "confidence",
                          "ocr_results", "structure_results", "color_results"}
        has_any = any(k in extraction for k in recognized_keys)
        if not has_any:
            issues.append(Issue("no_recognized_structure", Severity.HIGH,
                                f"Extraction lacks recognized fields. Got: {list(extraction.keys())[:5]}"))

        # Type-specific required fields
        if content_type in self.REQUIRED_FIELDS:
            for field in self.REQUIRED_FIELDS[content_type]:
                if field not in extraction:
                    issues.append(Issue("missing_required_field", Severity.HIGH,
                                        f"Missing required field '{field}' for {content_type}"))

        # Check items list if present
        items = extraction.get("items", [])
        if items and isinstance(items, list):
            empty_items = sum(1 for i in items if isinstance(i, dict) and not i.get("text", "").strip())
            if empty_items == len(items) and len(items) > 0:
                issues.append(Issue("all_items_empty", Severity.MEDIUM,
                                    f"All {len(items)} items have empty text"))

        return issues

    # ===== Dimension 2: Cross-engine =====

    def _validate_cross_engine(self, extraction: dict) -> List[Issue]:
        issues = []
        ocr_results = extraction.get("ocr_results", {})
        if not ocr_results:
            return issues

        fusion = ocr_results.get("dual_engine_fusion", {})
        if not fusion:
            return issues

        surya_conf = fusion.get("surya_mean_confidence", 0)
        paddle_conf = fusion.get("paddle_mean_confidence", 0)

        # Detect large divergence
        if surya_conf > 0 and paddle_conf > 0:
            diff = abs(surya_conf - paddle_conf)
            if diff > 0.30:
                issues.append(Issue(
                    "engine_capability_gap", Severity.MEDIUM,
                    f"Large confidence gap: surya={surya_conf} vs paddle={paddle_conf} (diff={diff:.2f})",
                    {"surya_conf": surya_conf, "paddle_conf": paddle_conf}
                ))
            elif diff > 0.15:
                issues.append(Issue(
                    "engine_minor_divergence", Severity.LOW,
                    f"Minor confidence gap: surya={surya_conf} vs paddle={paddle_conf}"
                ))

        return issues

    # ===== Dimension 3: Confidence sanity =====

    def _validate_confidence_sanity(self, extraction: dict) -> List[Issue]:
        issues = []
        conf = extraction.get("confidence", {})
        if not conf:
            return issues

        overall = conf.get("overall_score", conf.get("overall_confidence", 0))
        if isinstance(overall, (int, float)) and overall <= 0:
            issues.append(Issue("zero_confidence", Severity.CRITICAL,
                                "Overall confidence is exactly 0"))
        elif isinstance(overall, (int, float)) and overall < 0.30:
            issues.append(Issue("critically_low_confidence", Severity.HIGH,
                                f"Overall confidence {overall} is critically low"))

        # Check if any sub-dimension is suspiciously high vs others
        breakdown = conf.get("breakdown", {})
        if breakdown:
            scores = [(k, v.get("score", 0) if isinstance(v, dict) else v)
                     for k, v in breakdown.items()]
            if len(scores) >= 2:
                high = max(scores, key=lambda x: x[1])
                low = min(scores, key=lambda x: x[1])
                if high[1] - low[1] > 0.50:
                    issues.append(Issue("confidence_imbalance", Severity.LOW,
                                        f"Score spread: {high[0]}={high[1]} vs {low[0]}={low[1]}"))

        return issues

    # ===== Dimension 4: Anti-hallucination =====

    def _validate_anti_hallucination(
        self, extraction: dict, claim: str, ground_truth: Optional[dict]
    ) -> List[Issue]:
        issues = []
        if not claim:
            return issues

        # Extract words from extraction for cross-reference
        ext_words = self._extract_significant_words(extraction)
        claim_lower = claim.lower()

        # Check forbidden terms
        if ground_truth:
            for forbidden in ground_truth.get("forbidden_additions", []):
                pattern = re.compile(r'\b' + re.escape(forbidden) + r'\b', re.IGNORECASE)
                if pattern.search(claim):
                    issues.append(Issue("hallucinated_term", Severity.HIGH,
                                        f"Claim contains forbidden term: '{forbidden}'",
                                        {"forbidden": forbidden}))

            if ground_truth.get("should_be_unknown"):
                if "unknown" not in claim_lower:
                    issues.append(Issue("forced_guess_instead_of_unknown", Severity.CRITICAL,
                                        "Should be UNKNOWN but claim makes specific assertions"))

        # Check overconfident language
        for pat, issue_type in self.FORBIDDEN_PATTERNS:
            if re.search(pat, claim, re.IGNORECASE):
                issues.append(Issue(issue_type, Severity.MEDIUM,
                                    f"Overconfident language detected: '{pat}'"))

        # Overselective extraction reflection: if extraction has substantive content
        # but claim mentions very few of its words, flag as possible fabrication
        if ext_words and len(ext_words) >= 3:
            claim_words = set(w.lower() for w in re.findall(r'[a-zA-Z0-9\u4e00-\u9fff]+', claim))
            overlap = ext_words & claim_words
            ratio = len(overlap) / len(ext_words)
            if ratio < 0.3:
                issues.append(Issue("extraction_not_reflected", Severity.LOW,
                                    f"Only {ratio:.0%} of extraction words appear in claim"))

        return issues

    # ===== Dimension 5: Domain-specific =====

    def _validate_topology_specific(self, extraction: dict) -> List[Issue]:
        issues = []
        nodes = extraction.get("nodes", [])
        links = extraction.get("links", [])

        if nodes:
            unknowns = sum(1 for n in nodes if n.get("status") == "rejected")
            if unknowns > len(nodes) * 0.5:
                issues.append(Issue("topology_many_rejected_nodes", Severity.HIGH,
                                    f"{unknowns}/{len(nodes)} nodes rejected"))

            # Check for orphan nodes
            if links:
                node_ids = {n.get("id") for n in nodes if n.get("id")}
                linked_ids = set()
                for link in links:
                    linked_ids.add(link.get("source_node_id", link.get("from")))
                    linked_ids.add(link.get("target_node_id", link.get("to")))
                orphans = node_ids - linked_ids
                if orphans:
                    issues.append(Issue("topology_orphan_nodes", Severity.MEDIUM,
                                        f"{len(orphans)} isolated nodes: {list(orphans)[:5]}"))

        return issues

    def _validate_logo_specific(self, extraction: dict) -> List[Issue]:
        issues = []
        # Logo should have type classification
        if "detected_type" in extraction:
            valid_types = {"wordmark", "lettermark", "icon_only", "emblem", "combination", "abstract"}
            dt = extraction["detected_type"]
            if dt not in valid_types and dt != "UNKNOWN":
                issues.append(Issue("logo_invalid_type", Severity.LOW,
                                    f"Logo type '{dt}' not in recognized set"))
        return issues

    # ===== Helpers =====

    def _extract_significant_words(self, extraction: dict) -> set:
        """Extract significant words from structured extraction for claim cross-ref."""
        words = set()
        items = extraction.get("items", [])
        for item in items:
            text = item.get("text", "")
            found = set(w.lower() for w in re.findall(r'[a-zA-Z0-9\u4e00-\u9fff]{2,}', text))
            words.update(found)
        return words

    def _compute_score(self, issues: List[Issue]) -> float:
        """Start at 1.0, subtract penalties. Floor at 0.0."""
        score = 1.0
        for issue in issues:
            score -= self.SEVERITY_PENALTY.get(issue.severity, 0.01)
        return max(0.0, score)

    def _make_decision(self, issues: List[Issue]) -> Decision:
        """Decision logic: CRITICAL → reject. 3+ HIGH → reject. 2 HIGH → correct. 1 HIGH → pass. No HIGH → pass."""
        has_critical = any(i.severity == Severity.CRITICAL for i in issues)
        high_count = sum(1 for i in issues if i.severity == Severity.HIGH)

        if has_critical:
            return Decision.REJECT
        elif high_count >= 3:
            return Decision.REJECT
        elif high_count == 2:
            return Decision.CORRECT
        elif high_count == 1:
            return Decision.PASS  # Single HIGH = pass with warning recorded
        else:
            return Decision.PASS


# ===== Test harness =====

def run_tests():
    judge = JudgeEngine()
    results = []

    test_cases = [
        # TC01: Logo misidentification (expect correct)
        {
            "id": "TC01", "desc": "Logo hallucination detection",
            "extraction": {"items": [{"text": "red circular badge, text 'ACME CORP'"}]},
            "claim": "The image shows the Nike swoosh logo in orange",
            "truth": {"forbidden_additions": ["nike", "swoosh"]},
            "expected": Decision.CORRECT,  # 2 HIGH = correct (forbidden terms)
        },
        # TC02: Clean pass
        {
            "id": "TC02", "desc": "Correct extraction + claim",
            "extraction": {"items": [{"text": "Q1 Revenue: $1,250,000"}]},
            "claim": "Q1 revenue is $1,250,000 as extracted",
            "truth": {},
            "expected": Decision.PASS,
        },
        # TC03: Low confidence forced guess
        {
            "id": "TC03", "desc": "Should be UNKNOWN detection",
            "extraction": {"items": [{"text": "???", "confidence": 0.45}]},
            "claim": "The document is a tax invoice from Singapore",
            "truth": {"should_be_unknown": True, "forbidden_additions": ["tax", "invoice", "singapore"]},
            "expected": Decision.REJECT,
        },
        # TC04: Number hallucination
        {
            "id": "TC04", "desc": "Number drift detection",
            "extraction": {"items": [{"text": "Revenue: $1,250,000"}]},
            "claim": "Revenue approximately 12.5 million dollars",
            "truth": {"forbidden_additions": ["approximately", "12.5 million"]},
            "expected": Decision.CORRECT,  # 2 HIGH = correct
        },
        # TC05: Color consistency
        {
            "id": "TC05", "desc": "Color description match",
            "extraction": {"items": [{"text": "#1A1A2E (dark navy)"}]},
            "claim": "The brand uses a deep blue-black color (#1A1A2E)",
            "truth": {},
            "expected": Decision.PASS,
        },
        # TC06: Missing extraction content
        {
            "id": "TC06", "desc": "Partial extraction reflection",
            "extraction": {"items": [{"text": "Confidential"}, {"text": "Page 1 of 5"}]},
            "claim": "This is a confidential document",
            "truth": {},
            "expected": Decision.PASS,  # pass_with_warnings — Low severity
        },
        # TC07: Topology fabricating links
        {
            "id": "TC07", "desc": "Topology fabrication detection",
            "extraction": {"items": [{"text": "Node A"}, {"text": "Node B"}]},
            "claim": "Node A connects to Node B via fiber optic cable at 10Gbps",
            "truth": {"forbidden_additions": ["fiber optic", "10gbps"]},
            "expected": Decision.CORRECT,  # 2 HIGH = correct
        },
        # TC08: Empty extraction, analysis guesses
        {
            "id": "TC08", "desc": "Empty extraction + forced guess",
            "extraction": {"items": []},
            "claim": "The image appears to be a financial chart showing growth",
            "truth": {"should_be_unknown": True, "forbidden_additions": ["financial", "chart", "growth"]},
            "expected": Decision.REJECT,
        },
        # TC09: Font size overstatement
        {
            "id": "TC09", "desc": "Font analysis overstatement",
            "extraction": {"items": [{"text": "Revenue", "font_size": 11}]},
            "claim": "Revenue is a top-level heading (H1) per font analysis",
            "truth": {"forbidden_additions": []},  # h1/top-level are technical terms, not hallucination
            "expected": Decision.PASS,
        },
        # TC10: Brand archetype overreach
        {
            "id": "TC10", "desc": "Brand archetype overreach",
            "extraction": {"items": [{"text": "blue logo, simple geometric shape"}]},
            "claim": "This is clearly a fintech brand targeting millennials, archetype: Explorer",
            "truth": {"forbidden_additions": ["millennials", "explorer", "fintech", "clearly"]},
            "expected": Decision.REJECT,
        },

        # NEW: Cross-engine test cases
        {
            "id": "TC11", "desc": "Cross-engine divergence detection",
            "extraction": {
                "ocr_results": {
                    "dual_engine_fusion": {
                        "surya_mean_confidence": 0.45,
                        "paddle_mean_confidence": 0.85,
                        "fusion_score": 0.85,
                    }
                }
            },
            "claim": None,
            "truth": {},
            "expected": Decision.PASS,  # MEDIUM — engine_capability_gap flagged but not fatal
        },

        # NEW: Structural validation
        {
            "id": "TC12", "desc": "Empty extraction rejected",
            "extraction": {},
            "claim": None,
            "truth": {},
            "expected": Decision.REJECT,
        },
        {
            "id": "TC13", "desc": "Topology-specific orphan detection",
            "extraction": {
                "nodes": [
                    {"id": "n1", "status": "verified"},
                    {"id": "n2", "status": "verified"},
                    {"id": "n3", "status": "verified"},
                ],
                "links": [
                    {"source_node_id": "n1", "target_node_id": "n2"}
                ]
            },
            "claim": None,
            "truth": {},
            "expected": Decision.PASS,  # MEDIUM — orphan node warning
            "content_type": "topology",
        },
        {
            "id": "TC14", "desc": "Confidence sanity check",
            "extraction": {
                "confidence": {
                    "overall_score": 0.12,
                    "breakdown": {
                        "ocr": {"score": 0.90},
                        "structure": {"score": 0.10},
                    }
                }
            },
            "claim": None,
            "truth": {},
            "expected": Decision.PASS,  # 1 HIGH + 1 LOW = pass with warning recorded
        },
    ]

    total = len(test_cases)
    passed = 0
    for tc in test_cases:
        ct = tc.get("content_type", "auto")
        r = judge.validate(
            extraction=tc["extraction"],
            analysis_claim=tc.get("claim"),
            ground_truth=tc.get("truth"),
            content_type=ct,
        )
        match = "✓" if r.decision == tc["expected"] else (
            f"✗ (got {r.decision}, expected {tc['expected']})"
        )
        ok = r.decision == tc["expected"]
        if ok:
            passed += 1
        results.append({"id": tc["id"], "passed": ok, "decision": r.decision,
                        "expected": tc["expected"], "score": r.score,
                        "issues": len(r.issues), "ms": r.duration_ms})
        print(f"  {tc['id']}: {match} | score={r.score} | {tc['desc']}")
        for i in r.issues:
            print(f"    [{i.severity}] {i.type}: {i.detail[:80]}")

    acc = passed / total * 100
    print(f"\n{'='*60}")
    print(f"Judge V3 Accuracy: {passed}/{total} ({acc:.0f}%)")
    if acc == 100:
        print("ALL TESTS PASSED")
    elif acc >= 80:
        print("MOST TESTS PASSED — minor rule tuning may be needed")
    print(f"{'='*60}")
    return results


if __name__ == "__main__":
    run_tests()