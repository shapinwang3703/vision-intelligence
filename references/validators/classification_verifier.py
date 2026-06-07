#!/usr/bin/env python3
"""
Classification Verifier
=======================
Verifies that extraction output matches the expected field pattern
for the classified scene. Used as a self-consistency check:
if a file was classified as "chinese_invoice" but the extraction
didn't produce invoice_no or line_items, the classification may be wrong.

Primary export:
  verify_classification(scene_name: str, extracted_data: dict) -> ClassificationVerifyResult

Helper:
  suggest_alternate_scene(extracted_data: dict) -> Optional[str]
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


# ═══════════════════════════════════════════════════════════
# Data Structures
# ═══════════════════════════════════════════════════════════

@dataclass
class ClassificationVerifyResult:
    """Result of classification self-verification."""
    verified: bool          # True if extraction matches scene expectations
    score: float            # 0.0-1.0, proportion of expected fields found
    missing: List[str]      # expected fields not found
    found: List[str]        # expected fields that were found
    action: str             # "PASS" | "FLAG" | "RECLASSIFY"


# ═══════════════════════════════════════════════════════════
# Scene Expected Fields Map
# ═══════════════════════════════════════════════════════════

SCENE_EXPECTED_FIELDS: Dict[str, List[str]] = {
    "chinese_invoice": [
        "invoice_no",
        "grand_total",
        "line_items",
        "buyer.name",
        "seller.name",
        "buyer.tax_id",
    ],
    "circuit_invoice": [
        "invoice_no",
        "line_items",
        "total_amount",
    ],
    "brand_logo": [
        "dominant_color",
        "confidence",
    ],
    "topology_diagram": [
        "nodes",
        "edges",
        "node_count",
    ],
    "network_incident": [
        "timeline",
        "root_cause",
    ],
    "general_document": [
        "text",  # At minimum should have extracted text
    ],
}


# ═══════════════════════════════════════════════════════════
# Core Logic
# ═══════════════════════════════════════════════════════════

def _get_nested(data: Dict[str, Any], dotted_key: str) -> Tuple[bool, Any]:
    """
    Traverse a nested dict using 'dotted.path.syntax'.
    Returns (exists, value) where exists is True if the key path
    resolves to a non-None, non-empty value.
    """
    parts = dotted_key.split(".")
    current = data
    for part in parts:
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return False, None
    # Check for non-empty
    exists = current is not None and current != "" and current != []
    return exists, current


def _check_field(data: Dict[str, Any], field: str) -> Tuple[bool, bool]:
    """
    Check whether a field (possibly dotted) exists and is non-empty
    in the extracted data.
    Returns (is_missing, is_found).
    """
    if "." in field:
        exists, _ = _get_nested(data, field)
    else:
        value = data.get(field)
        exists = value is not None and value != "" and value != []

    if exists:
        return False, True   # not missing, found
    else:
        return True, False   # missing, not found


def verify_classification(
    scene_name: str,
    extracted_data: Dict[str, Any],
) -> ClassificationVerifyResult:
    """
    Verify that the extracted data matches the expected field pattern
    for the given scene classification.

    Algorithm:
      1. Get expected fields for the classified scene.
      2. For each expected field, check if it exists and is non-empty
         in the extracted data (supports dotted.path.syntax for nested fields).
      3. Compute score = found / total_expected.
      4. Determine action:
         - score >= 0.6 → "PASS" (classification likely correct)
         - score >= 0.3 → "FLAG" (potentially misclassified)
         - score < 0.3  → "RECLASSIFY" (almost certainly wrong scene)

    Args:
        scene_name: The scene that was classified (e.g. "chinese_invoice").
        extracted_data: The extraction output dict.

    Returns:
        ClassificationVerifyResult with score, missing/found lists, and action.
    """
    expected = SCENE_EXPECTED_FIELDS.get(scene_name, [])
    if not expected:
        # Unknown scene or no expected fields defined → default PASS
        return ClassificationVerifyResult(
            verified=True,
            score=1.0,
            missing=[],
            found=[],
            action="PASS",
        )

    missing: List[str] = []
    found: List[str] = []

    for field in expected:
        is_missing, is_found = _check_field(extracted_data, field)
        if is_missing:
            missing.append(field)
        if is_found:
            found.append(field)

    total = len(expected)
    score = len(found) / total if total > 0 else 1.0
    score = round(score, 4)

    # Determine action
    if score >= 0.6:
        action = "PASS"
    elif score >= 0.3:
        action = "FLAG"
    else:
        action = "RECLASSIFY"

    verified = action == "PASS"

    return ClassificationVerifyResult(
        verified=verified,
        score=score,
        missing=missing,
        found=found,
        action=action,
    )


def suggest_alternate_scene(
    extracted_data: Dict[str, Any],
) -> Optional[str]:
    """
    Find which alternate scene has the best match score for the
    extracted data. Useful when the original classification appears
    to be wrong.

    Scores every known scene (except 'general_document' which is
    the fallback for everything) and returns the scene name with
    the highest score — but only if that score exceeds a minimum
    threshold (0.3). Otherwise returns None.

    Args:
        extracted_data: The extraction output dict.

    Returns:
        The best-matching alternate scene name, or None.
    """
    candidates = {}
    for scene_name, expected_fields in SCENE_EXPECTED_FIELDS.items():
        if scene_name == "general_document":
            continue  # skip fallback scene
        if not expected_fields:
            continue

        result = verify_classification(scene_name, extracted_data)
        candidates[scene_name] = result.score

    if not candidates:
        return None

    # Pick best
    best_scene = max(candidates, key=candidates.get)
    best_score = candidates[best_scene]

    # Only return if score is above minimum threshold
    if best_score >= 0.3:
        return best_scene
    return None


def score_all_scenes(
    extracted_data: Dict[str, Any],
) -> Dict[str, float]:
    """
    Return scores for ALL known scenes against the extracted data.
    Useful for debugging or diagnostics.

    Args:
        extracted_data: The extraction output dict.

    Returns:
        Dict mapping scene_name -> score (0.0-1.0).
    """
    scores = {}
    for scene_name, expected_fields in SCENE_EXPECTED_FIELDS.items():
        if not expected_fields:
            scores[scene_name] = 1.0
            continue
        result = verify_classification(scene_name, extracted_data)
        scores[scene_name] = result.score
    return scores


# ═══════════════════════════════════════════════════════════
# Quick self-test (run with: python classification_verifier.py)
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":
    # Test 1: Correct classification
    print("=== Test 1: Correct chinese_invoice classification ===")
    data1 = {
        "invoice_no": "12345678",
        "grand_total": "1000.00",
        "line_items": [{"name": "item1"}],
        "buyer": {"name": "Buyer Co", "tax_id": "TAX123"},
        "seller": {"name": "Seller Co"},
    }
    result1 = verify_classification("chinese_invoice", data1)
    print(f"  Score: {result1.score}, Action: {result1.action}")
    print(f"  Found: {result1.found}, Missing: {result1.missing}")

    # Test 2: Wrong classification (circuit data classified as chinese_invoice)
    print("\n=== Test 2: Mismatch — circuit data under chinese_invoice ===")
    data2 = {
        "invoice_no": "INV-001",
        "line_items": [{"id": "CKT-1"}],
        "total_amount": "500.00",
    }
    result2 = verify_classification("chinese_invoice", data2)
    print(f"  Score: {result2.score}, Action: {result2.action}")
    print(f"  Found: {result2.found}, Missing: {result2.missing}")

    # Test 3: Suggest alternate
    print("\n=== Test 3: suggest_alternate_scene ===")
    alt = suggest_alternate_scene(data2)
    print(f"  Suggested alternate: {alt}")

    # Test 4: All scene scores
    print("\n=== Test 4: score_all_scenes ===")
    scores = score_all_scenes(data2)
    for name, s in sorted(scores.items(), key=lambda x: x[1], reverse=True):
        print(f"  {name}: {s:.2f}")

    print("\n✅ All tests completed.")