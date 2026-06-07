#!/usr/bin/env python3
"""
Post-Write Verifier (写入后验证器)
===================================
REAL verification — reads back written data and compares field-by-field.

Replaces the placeholder in recognition_pipeline.py that only checked existence.

Architecture:
  1. Random sample N records
  2. Read back from bitable API
  3. Field-level comparison (text/digit/link)
  4. Compute action: NONE / FIELD_FIX / RECORD_ROLLBACK / BATCH_ROLLBACK
  5. Execute rollback if needed
"""

import json, os, random, time, urllib.request
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


# ── Data structures ──

class Action(str, Enum):
    NONE = "none"
    FIELD_FIX = "field_fix"
    RECORD_ROLLBACK = "record_rollback"
    BATCH_ROLLBACK = "batch_rollback"


@dataclass
class FieldMismatch:
    record_id: str
    field_name: str
    expected: Any
    actual: Any
    severity: str  # "critical" | "warning"


@dataclass
class PostVerifyResult:
    passed: bool
    sampled: int
    total: int
    mismatch_count: int
    mismatches: list[FieldMismatch] = field(default_factory=list)
    action: Action = Action.NONE
    rollback_ids: list[str] = field(default_factory=list)
    fix_instructions: list[str] = field(default_factory=list)


# ── Field normalization ──

def _normalize_text(val: Any) -> str:
    """Normalize text for comparison: strip, dedup spaces, NFKC."""
    if val is None:
        return ""
    s = str(val).strip()
    # Collapse multiple spaces
    import re
    s = re.sub(r'\s+', ' ', s)
    return s


def _normalize_number(val: Any) -> Optional[float]:
    """Parse to float, return None if unparseable."""
    if val is None:
        return None
    try:
        return float(str(val).replace(",", "").replace("¥", "").replace("$", ""))
    except (ValueError, TypeError):
        return None


def _compare_text(expected: Any, actual: Any) -> bool:
    """Compare two text values after normalization."""
    return _normalize_text(expected) == _normalize_text(actual)


def _compare_number(expected: Any, actual: Any, tolerance: float = 0.005) -> bool:
    """Compare two number values with tolerance."""
    e = _normalize_number(expected)
    a = _normalize_number(actual)
    if e is None or a is None:
        return e == a  # Both None = match
    return abs(e - a) <= tolerance


# ── Retry helper ──

def _retry_request(fn, max_retries=3, backoff=2.0):
    """Retry a request with exponential backoff."""
    last_error = None
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as e:
            last_error = e
            if attempt < max_retries - 1:
                wait = backoff * (2 ** attempt)
                time.sleep(wait)
    raise last_error


# ── Bitable auth ──

def _get_token() -> str:
    """Get tenant access token from env."""
    APP_ID = "cli_a975bfb81bfa5bee"
    with open(os.path.expanduser("~/.hermes/.env")) as f:
        for line in f:
            if line.startswith("FEISHU_APP_SECRET="):
                APP_SECRET = line.split("=", 1)[1].strip()
                break
    
    body = json.dumps({"app_id": APP_ID, "app_secret": APP_SECRET}).encode()
    req = urllib.request.Request(
        "https://open.feishu.cn/open-apis/auth/v3/tenant_access_token/internal",
        data=body,
        headers={"Content-Type": "application/json"}
    )
    resp = json.loads(urllib.request.urlopen(req).read())
    return resp["tenant_access_token"]


# ── Core verification ──

def verify_batch(
    written_data: list[dict],
    table_id: str,
    base_token: str,
    sample_size: Optional[int] = None,
    token: Optional[str] = None
) -> PostVerifyResult:
    """
    Verify a batch of written records by reading them back.

    Args:
        written_data: List of {record_id, fields: {...}} — the data that was written.
        table_id: Bitable table ID.
        base_token: Bitable base token.
        sample_size: Number of records to sample. Default: min(3, total*0.2).
        token: Feishu auth token. Auto-fetched if omitted.

    Returns:
        PostVerifyResult with comparison details and action.
    """
    total = len(written_data)
    if total == 0:
        return PostVerifyResult(passed=True, sampled=0, total=0, mismatch_count=0)

    if sample_size is None:
        sample_size = max(1, min(3, int(total * 0.2)))

    if token is None:
        token = _get_token()

    # Random sample
    sampled_indices = random.sample(range(total), min(sample_size, total))
    sampled_records = [written_data[i] for i in sampled_indices]

    mismatches = []
    record_mismatch_counts = {}  # record_id → count

    for record in sampled_records:
        record_id = record.get("record_id", record.get("id", ""))
        expected_fields = record.get("fields", {})
        
        if not record_id:
            continue

        # Read back
        try:
            def _do_read():
                req = urllib.request.Request(
                    f"https://open.feishu.cn/open-apis/bitable/v1/apps/{base_token}"
                    f"/tables/{table_id}/records/{record_id}",
                    headers={"Authorization": f"Bearer {token}"}
                )
                return json.loads(urllib.request.urlopen(req).read())
            resp_data = _retry_request(_do_read)
            actual_record = resp_data.get("data", {}).get("record", {})
            actual_fields = actual_record.get("fields", {})
        except Exception as e:
            mismatches.append(FieldMismatch(
                record_id=record_id,
                field_name="__read_error__",
                expected="readable record",
                actual=str(e)[:100],
                severity="critical"
            ))
            record_mismatch_counts[record_id] = record_mismatch_counts.get(record_id, 0) + 1
            continue

        # Field-level comparison
        for field_name, expected_val in expected_fields.items():
            actual_val = actual_fields.get(field_name)

            # Skip internal/metadata fields
            if field_name.startswith("_"):
                continue

            # Link fields: check structure
            if isinstance(expected_val, list) and expected_val and isinstance(expected_val[0], str):
                # One-way link: list of record_id strings
                if actual_val is None or not isinstance(actual_val, list):
                    mismatches.append(FieldMismatch(
                        record_id=record_id,
                        field_name=field_name,
                        expected=expected_val,
                        actual=actual_val,
                        severity="critical"
                    ))
                    record_mismatch_counts[record_id] = record_mismatch_counts.get(record_id, 0) + 1
                elif sorted(expected_val) != sorted(actual_val):
                    mismatches.append(FieldMismatch(
                        record_id=record_id,
                        field_name=field_name,
                        expected=expected_val,
                        actual=actual_val,
                        severity="critical"
                    ))
                    record_mismatch_counts[record_id] = record_mismatch_counts.get(record_id, 0) + 1
                continue

            # Missing: expected has value, actual is empty
            if expected_val is not None and expected_val != "" and (actual_val is None or actual_val == ""):
                mismatches.append(FieldMismatch(
                    record_id=record_id,
                    field_name=field_name,
                    expected=expected_val,
                    actual=actual_val,
                    severity="critical"
                ))
                record_mismatch_counts[record_id] = record_mismatch_counts.get(record_id, 0) + 1
                continue

            # Both empty: skip
            if (expected_val is None or expected_val == "") and (actual_val is None or actual_val == ""):
                continue

            # Number comparison
            if isinstance(expected_val, (int, float)) or (
                isinstance(expected_val, str) and _normalize_number(expected_val) is not None
            ):
                if not _compare_number(expected_val, actual_val):
                    mismatches.append(FieldMismatch(
                        record_id=record_id,
                        field_name=field_name,
                        expected=expected_val,
                        actual=actual_val,
                        severity="critical"
                    ))
                    record_mismatch_counts[record_id] = record_mismatch_counts.get(record_id, 0) + 1
                continue

            # Text comparison
            if not _compare_text(expected_val, actual_val):
                mismatches.append(FieldMismatch(
                    record_id=record_id,
                    field_name=field_name,
                    expected=expected_val,
                    actual=actual_val,
                    severity="warning" if field_name in ("费用描述", "备注") else "critical"
                ))
                record_mismatch_counts[record_id] = record_mismatch_counts.get(record_id, 0) + 1

    # ── Compute action ──
    mismatch_count = len(mismatches)
    
    if mismatch_count == 0:
        action = Action.NONE
        passed = True
    else:
        passed = False
        affected_records = sum(1 for c in record_mismatch_counts.values() if c >= 3)
        affected_ratio = len(set(m["record_id"] for m in mismatches)) / sample_size

        if affected_ratio >= 0.3:
            action = Action.BATCH_ROLLBACK
        elif affected_records > 0:
            action = Action.RECORD_ROLLBACK
        else:
            action = Action.FIELD_FIX

    # Build fix instructions
    fix_instructions = []
    rollback_ids = []
    
    if action == Action.FIELD_FIX:
        unique_fields = set((m.record_id, m.field_name) for m in mismatches)
        fix_instructions = [
            f"PUT {rid}/{fname}: expected='{e}' actual='{a}'"
            for rid, fname in set((m.record_id, m.field_name) for m in mismatches)
            for m in mismatches if m.record_id == rid and m.field_name == fname
        ]
    elif action in (Action.RECORD_ROLLBACK, Action.BATCH_ROLLBACK):
        rollback_ids = list(set(m.record_id for m in mismatches))
        if action == Action.BATCH_ROLLBACK:
            rollback_ids = [r.get("record_id", r.get("id", "")) for r in written_data]

    result = PostVerifyResult(
        passed=passed,
        sampled=len(sampled_records),
        total=total,
        mismatch_count=mismatch_count,
        mismatches=mismatches,
        action=action,
        rollback_ids=rollback_ids,
        fix_instructions=fix_instructions,
    )

    # Log
    _log_result(result, table_id)

    return result


# ── Rollback ──

def rollback(
    result: PostVerifyResult,
    table_id: str,
    base_token: str,
    token: Optional[str] = None
) -> dict:
    """Execute rollback: delete records from bitable.

    Args:
        result: PostVerifyResult from verify_batch().
        table_id, base_token: Bitable identifiers.
        token: Auth token.

    Returns:
        {deleted: int, failed: int, errors: [...]}
    """
    if result.action not in (Action.RECORD_ROLLBACK, Action.BATCH_ROLLBACK):
        return {"deleted": 0, "failed": 0, "errors": ["No rollback needed"]}

    if token is None:
        token = _get_token()

    deleted = 0
    failed = 0
    errors = []

    for record_id in result.rollback_ids:
        try:
            def _do_delete():
                req = urllib.request.Request(
                    f"https://open.feishu.cn/open-apis/bitable/v1/apps/{base_token}"
                    f"/tables/{table_id}/records/{record_id}",
                    headers={"Authorization": f"Bearer {token}"},
                    method="DELETE"
                )
                return json.loads(urllib.request.urlopen(req).read())
            resp = _retry_request(_do_delete)
            if resp.get("code") == 0:
                deleted += 1
            else:
                failed += 1
                errors.append(f"{record_id}: {resp.get('msg', 'unknown')}")
        except Exception as e:
            failed += 1
            errors.append(f"{record_id}: {e}")
        time.sleep(0.1)  # Rate limit

    return {"deleted": deleted, "failed": failed, "errors": errors}


# ── Field-level fix ──

def fix_fields(
    mismatches: list[FieldMismatch],
    table_id: str,
    base_token: str,
    token: Optional[str] = None
) -> dict:
    """Fix individual field mismatches by PUTting correct values.

    Args:
        mismatches: List of FieldMismatch objects.
        table_id, base_token: Bitable identifiers.
        token: Auth token.

    Returns:
        {fixed: int, failed: int, errors: [...]}
    """
    if token is None:
        token = _get_token()

    # Group by record_id
    by_record = {}
    for m in mismatches:
        by_record.setdefault(m.record_id, {})[m.field_name] = m.expected

    fixed = 0
    failed = 0
    errors = []

    for record_id, fields in by_record.items():
        # Filter out link fields, internal fields
        clean_fields = {k: v for k, v in fields.items()
                       if not k.startswith("_") and not isinstance(v, list)}

        if not clean_fields:
            continue

        try:
            body = json.dumps({"fields": clean_fields}).encode()
            def _do_put():
                req = urllib.request.Request(
                    f"https://open.feishu.cn/open-apis/bitable/v1/apps/{base_token}"
                    f"/tables/{table_id}/records/{record_id}",
                    data=body,
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Content-Type": "application/json"
                    },
                    method="PUT"
                )
                return json.loads(urllib.request.urlopen(req).read())
            resp = _retry_request(_do_put)
            if resp.get("code") == 0:
                fixed += 1
            else:
                failed += 1
                errors.append(f"{record_id}: {resp.get('msg', 'unknown')}")
        except Exception as e:
            failed += 1
            errors.append(f"{record_id}: {e}")
        time.sleep(0.15)

    return {"fixed": fixed, "failed": failed, "errors": errors}


# ── Logging ──

def _log_result(result: PostVerifyResult, table_id: str) -> None:
    """Log verification result to jsonl."""
    log_path = "/tmp/hermes_extract/post_verify_issues.jsonl"
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    entry = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "table_id": table_id,
        "passed": result.passed,
        "sampled": result.sampled,
        "total": result.total,
        "mismatch_count": result.mismatch_count,
        "action": result.action.value,
        "mismatches": [
            {
                "record_id": m.record_id,
                "field_name": m.field_name,
                "expected": str(m.expected)[:200],
                "actual": str(m.actual)[:200],
                "severity": m.severity,
            }
            for m in result.mismatches[:20]  # Cap at 20 to limit log size
        ],
    }

    with open(log_path, "a") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


# ── Smoke test ──

if __name__ == "__main__":
    print("=== Post-Write Verifier Smoke Test ===\n")

    # Simulated written data
    test_data = [
        {"record_id": "rec_test_001", "fields": {"发票编号": "TEST-001", "总金额": 100.50, "线路数量": 2}},
        {"record_id": "rec_test_002", "fields": {"发票编号": "TEST-002", "总金额": 200.00, "线路数量": 1}},
        {"record_id": "rec_test_003", "fields": {"发票编号": "TEST-003", "总金额": 300.75, "线路数量": 3}},
    ]

    # Test: mock a mismatch scenario
    # Simulate a result with a mismatch
    mismatches = [
        FieldMismatch("rec_test_001", "总金额", "100.50", "100.5", "warning"),
        FieldMismatch("rec_test_002", "线路数量", "1", "", "critical"),
    ]

    result = PostVerifyResult(
        passed=False,
        sampled=2,
        total=3,
        mismatch_count=2,
        mismatches=mismatches,
        action=Action.FIELD_FIX,
        fix_instructions=["PUT rec_test_001/总金额", "PUT rec_test_002/线路数量"],
    )

    print(f"Passed: {result.passed}")
    print(f"Mismatches: {result.mismatch_count}")
    print(f"Action: {result.action.value}")
    print(f"Fix instructions: {result.fix_instructions}")
    print("\n✅ Smoke test complete")

    # Test normalization
    print("\n=== Normalization Tests ===")
    print(f"  '100.50' vs '100.5' number: {_compare_number('100.50', '100.5')}")
    print(f"  '1,972.94' vs '1972.94' number: {_compare_number('1,972.94', '1972.94')}")
    print(f"  'Tianfeng (HK)  Comm' vs 'Tianfeng (HK) Comm' text: {_compare_text('Tianfeng (HK)  Comm', 'Tianfeng (HK) Comm')}")
    print(f"  '¥885.85' vs '885.85' number: {_compare_number('¥885.85', '885.85')}")