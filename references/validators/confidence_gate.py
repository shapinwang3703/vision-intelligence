#!/usr/bin/env python3
"""
Confidence Gate — 5-Rule Engine
================================
插入位置：Pipeline 输出 → Gate → DeepSeek Analysis

三态输出：
  pass  → 正常放行，附信号质量评分
  flag  → 放行但 confidence 打折 (×0.7)，标注风险原因
  block → 阻断，直接返回 "无法识别" + 原因

5 条规则：
  G1: OCR Silence — 三引擎全空
  G2: OCR Divergence — 引擎间矛盾过大
  G3: Color Ambiguity — 单色/双色占比过高
  G4: Low Consensus — 所有引擎置信度过低
  G5: Text-Color Mismatch — 有文字但无彩色
"""

import json
from typing import Dict, List, Tuple

# ── Rule Definitions ──────────────────────────────────────

RULES = {
    "G1": {
        "name": "OCR Silence",
        "desc": "所有引擎 text_count = 0",
        "severity": "critical",
        "action": "block",
        "message": "图片中无可识别文字：三引擎均未检出文本。图片可能为纯图形/logo/装饰元素，或使用了OCR无法识别的定制字体。"
    },
    "G2": {
        "name": "OCR Divergence",
        "desc": "引擎间 text_count 差异过大（std > mean × 2）",
        "severity": "warning",
        "action": "flag",
        "discount": 0.7,
        "message": "OCR引擎结果严重分歧：不同引擎检出的文本数量差异过大，图片质量或字体可能不一致。"
    },
    "G3": {
        "name": "Color Ambiguity",
        "desc": "最大颜色占比 > 80%，或只有 ≤2 个颜色集群",
        "severity": "warning",
        "action": "flag",
        "discount": 0.75,
        "message": "颜色信号弱：图片颜色过于单一，可能为图标、装饰元素或单色品牌标识，非信息密集型内容。"
    },
    "G4": {
        "name": "Low Consensus",
        "desc": "所有引擎 conf < 0.3",
        "severity": "critical",
        "action": "block",
        "message": "图片质量过低：所有OCR引擎置信度均低于0.3。图片可能模糊、损坏、分辨率不足或格式异常。"
    },
    "G5": {
        "name": "Text-Color Mismatch",
        "desc": "有文字检出但颜色仅为灰/白/黑色",
        "severity": "info",
        "action": "flag",
        "discount": 0.85,
        "message": "可能为扫描件或黑白文档：检测到文字但颜色信号缺失（仅灰/白/黑），非品牌图像或彩色内容。"
    }
}

# ── Gate Engine ──────────────────────────────────────────

def evaluate_gate(ocr_results: List[Dict], color_palette: List[Dict]) -> Dict:
    """
    Run all 5 rules against pipeline output.

    Args:
        ocr_results: [
            {"engine": "paddleocr", "conf": 0.85, "text_count": 12},
            {"engine": "surya_ocr", "conf": 0.92, "text_count": 15},
            {"engine": "tesseract", "conf": 0.61, "text_count": 9},
        ]
        color_palette: [
            {"hex": "#FFFFFF", "ratio": 0.42},
            {"hex": "#0084BD", "ratio": 0.29},
            ...
        ]

    Returns:
        {
            "decision": "pass|flag|block",
            "active_rules": ["G1", "G3"],
            "confidence_multiplier": 0.75,  # None if pass
            "risk_level": "low|medium|high|critical",
            "summary": str,
            "details": { "G1": {...}, "G3": {...} }
        }
    """
    active_rules = {}
    triggered_ids = []
    
    texts = [r.get("text_count", 0) for r in ocr_results]
    confs = [r.get("conf", 0) for r in ocr_results]
    
    # ── G1: OCR Silence ──
    # Check actual valid texts, not just count
    # Gate needs the actual texts to judge quality, but for now check counts
    # If ALL engines have count=0 → silence
    # Also: if counts exist but all are gibberish (single char, same char), flag
    if all(t == 0 for t in texts):
        active_rules["G1"] = RULES["G1"]
        triggered_ids.append("G1")
    
    # ── G2: OCR Divergence ──
    if len(texts) >= 2 and sum(texts) > 0:
        mean_t = sum(texts) / len(texts)
        if mean_t > 0:
            variance = sum((t - mean_t) ** 2 for t in texts) / len(texts)
            std_t = variance ** 0.5
            cv = std_t / mean_t  # coefficient of variation
            if cv > 0.8:  # CV > 0.8 = high divergence
                active_rules["G2"] = RULES["G2"]
                triggered_ids.append("G2")
    
    # ── G3: Color Ambiguity ──
    if color_palette:
        max_ratio = color_palette[0]["ratio"]
        color_count = len(color_palette)
        if max_ratio > 0.80 or color_count <= 2:
            active_rules["G3"] = RULES["G3"]
            triggered_ids.append("G3")
    
    # ── G4: Low Consensus ──
    if confs and all(c < 0.3 for c in confs):
        active_rules["G4"] = RULES["G4"]
        triggered_ids.append("G4")

    # ── G5: Text-Color Mismatch ──
    if sum(texts) > 0 and color_palette:
        # Check if all colors are gray/white/black
        def is_achromatic(hex_str):
            h = hex_str.lstrip("#")
            r, g, b = int(h[0:2],16), int(h[2:4],16), int(h[4:6],16)
            return abs(r - g) < 15 and abs(g - b) < 15 and abs(r - b) < 15
        
        if all(is_achromatic(p["hex"]) for p in color_palette):
            active_rules["G5"] = RULES["G5"]
            triggered_ids.append("G5")
    
    # ── Determine decision ──
    if not active_rules:
        return {
            "decision": "pass",
            "active_rules": [],
            "confidence_multiplier": None,
            "risk_level": "low",
            "summary": "All signals正常, no risk detected.",
            "details": {}
        }
    
    has_block = any(r["action"] == "block" for r in active_rules.values())
    has_flag = any(r["action"] == "flag" for r in active_rules.values())
    
    if has_block:
        decision = "block"
        risk_level = "critical"
        multiplier = None  # blocked — no analysis happens
    elif has_flag:
        decision = "flag"
        # Use the most aggressive discount
        discounts = [r.get("discount", 1.0) for r in active_rules.values() if r["action"] == "flag"]
        multiplier = min(discounts) if discounts else 1.0
        risk_level = "medium"
    else:
        decision = "pass"
        risk_level = "low"
        multiplier = None
    
    # Build summary
    messages = [r["message"] for r in active_rules.values()]
    summary = " | ".join(messages) if messages else "No issues."
    
    return {
        "decision": decision,
        "active_rules": triggered_ids,
        "confidence_multiplier": multiplier,
        "risk_level": risk_level,
        "summary": summary,
        "details": {rid: {"name": RULES[rid]["name"], "action": RULES[rid]["action"]} for rid in triggered_ids}
    }


# ── Convenience: test with pipeline output ────────────────

def gate_from_pipeline(pipeline_output: Dict) -> Dict:
    """
    Accept the full pipeline output dict and extract what Gate needs.
    pipeline_output is the dict returned by the Vision Pipeline.
    """
    ocr_results = []
    for eng in ["paddleocr", "surya_ocr", "tesseract"]:
        ocr_results.append({
            "engine": eng,
            "conf": pipeline_output.get(f"{eng}_conf", 0),
            "text_count": pipeline_output.get(f"{eng}_texts", 0)
        })
    
    color_palette = pipeline_output.get("colors", pipeline_output.get("palette", []))
    
    return evaluate_gate(ocr_results, color_palette)


# ── Test ──────────────────────────────────────────────────

if __name__ == "__main__":
    # Test 1: Normal document
    print("=== Test 1: Normal document (should PASS) ===")
    ocr = [
        {"engine": "paddleocr", "conf": 0.95, "text_count": 45},
        {"engine": "surya_ocr", "conf": 0.92, "text_count": 48},
        {"engine": "tesseract", "conf": 0.78, "text_count": 40},
    ]
    colors = [
        {"hex": "#FFFFFF", "ratio": 0.55},
        {"hex": "#333333", "ratio": 0.25},
        {"hex": "#0066CC", "ratio": 0.10},
        {"hex": "#FF6600", "ratio": 0.08},
    ]
    r = evaluate_gate(ocr, colors)
    print(json.dumps(r, ensure_ascii=False, indent=2))
    
    # Test 2: Tianfeng logo (should BLOCK)
    print("\n=== Test 2: Tianfeng logo (should BLOCK — G1) ===")
    ocr2 = [
        {"engine": "paddleocr", "conf": 0.73, "text_count": 0},
        {"engine": "surya_ocr", "conf": 0.94, "text_count": 0},
        {"engine": "tesseract", "conf": 0.61, "text_count": 0},
    ]
    colors2 = [
        {"hex": "#FFFFFF", "ratio": 0.36},
        {"hex": "#0084BD", "ratio": 0.29},
        {"hex": "#009CB1", "ratio": 0.22},
        {"hex": "#00B5A5", "ratio": 0.13},
    ]
    r2 = evaluate_gate(ocr2, colors2)
    print(json.dumps(r2, ensure_ascii=False, indent=2))
    
    # Test 3: Blurred image (should BLOCK — G4)
    print("\n=== Test 3: Blurred image (should BLOCK — G4) ===")
    ocr3 = [
        {"engine": "paddleocr", "conf": 0.15, "text_count": 2},
        {"engine": "surya_ocr", "conf": 0.22, "text_count": 3},
        {"engine": "tesseract", "conf": 0.10, "text_count": 1},
    ]
    colors3 = [{"hex": "#CCCCCC", "ratio": 0.90}, {"hex": "#666666", "ratio": 0.10}]
    r3 = evaluate_gate(ocr3, colors3)
    print(json.dumps(r3, ensure_ascii=False, indent=2))
    
    # Test 4: Divergent OCR (should FLAG — G2)
    print("\n=== Test 4: Divergent OCR (should FLAG — G2) ===")
    ocr4 = [
        {"engine": "paddleocr", "conf": 0.90, "text_count": 50},
        {"engine": "surya_ocr", "conf": 0.88, "text_count": 3},
        {"engine": "tesseract", "conf": 0.60, "text_count": 2},
    ]
    colors4 = [{"hex": "#FFFFFF", "ratio": 0.60}, {"hex": "#000000", "ratio": 0.30}]
    r4 = evaluate_gate(ocr4, colors4)
    print(json.dumps(r4, ensure_ascii=False, indent=2))
    
    # Test 5: Black/white document (should FLAG — G5)
    print("\n=== Test 5: B&W document (should FLAG — G5) ===")
    ocr5 = [
        {"engine": "paddleocr", "conf": 0.85, "text_count": 30},
        {"engine": "surya_ocr", "conf": 0.82, "text_count": 32},
        {"engine": "tesseract", "conf": 0.70, "text_count": 28},
    ]
    colors5 = [{"hex": "#FFFFFF", "ratio": 0.70}, {"hex": "#000000", "ratio": 0.25}]
    r5 = evaluate_gate(ocr5, colors5)
    print(json.dumps(r5, ensure_ascii=False, indent=2))
    
    print("\n✅ All gate rules tested.")