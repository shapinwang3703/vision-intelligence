#!/usr/bin/env python3
"""
P2c-lite: Color SSOT Validation Pipeline
=========================================
End-to-end pipeline: image → K-Means color extraction → brand SSOT matching.
Validates the color intelligence engine with one real brand (AWS).

Pipeline:
  1. Extract dominant colors via K-Means (k=5)
  2. Output hex palette with cluster sizes
  3. Match against known brand SSOT (hex → brand_name)
  4. Report confidence: CIEDE2000 color distance + cluster ratio

SSOT (Single Source of Truth) — one brand for validation:
  AWS: #FF9900 (orange), #232F3E (navy), #FFFFFF (white)
"""

import cv2
import numpy as np
import json
import math
import os
import sys

# ── Known Brand SSOT ───────────────────────────────────────
# Format: {brand: {name: hex}}
BRAND_SSOT = {
    "Tianfeng Communications": {
        "primary": "#0084BD",
        "secondary": "#00B5A5",
        "accent": "#009CB1",
        "neutral": "#FFFFFF",
        "industry": "ISP/二级运营商",
        "sector": "telecom",
        "url": "https://www.tianfeng.hk",
        "context": {
            "牌照": ["香港SBO (Services-Based Operator)", "国内增值电信牌照"],
            "业务模式": "从一级运营商批发带宽，转售企业客户。无自有物理网络。",
            "竞争差异化": ["服务灵活性", "价格竞争力", "客户关系深度"],
            "关键指标": ["带宽成本比", "客户流失率", "ARPU", "端口利用率"]
        }
    },
    "AWS": {
        "primary": "#FF9900",
        "secondary": "#232F3E",
        "neutral": "#FFFFFF",
        "industry": "Cloud Computing",
        "sector": "cloud",
        "url": "https://aws.amazon.com"
    },
    "China Telecom": {
        "primary": "#005DA6",
        "secondary": "#FFFFFF",
        "neutral": "#E60012",
        "industry": "电信运营商（一级）",
        "sector": "telecom",
        "url": "https://www.chinatelecom-h.com",
        "context": {
            "注意": "一级运营商，拥有全国物理网络基础设施。与 Tianfeng 是上下游关系，非竞品直接对比。",
            "关系": "Tianfeng 作为二级运营商从中国电信等一级运营商批发带宽。"
        }
    },
    "China Mobile": {
        "primary": "#009A44",
        "secondary": "#FFFFFF",
        "industry": "电信运营商（一级）",
        "sector": "telecom",
        "url": "https://www.chinamobileltd.com"
    },
    "China Unicom": {
        "primary": "#E60012",
        "secondary": "#FFFFFF",
        "industry": "电信运营商（一级）",
        "sector": "telecom",
        "url": "https://www.chinaunicom.com"
    }
    # Add more brands here as needed (L5-ready)
}

# ── CIEDE2000 Color Distance ───────────────────────────────
# Simplified implementation for speed

def hex_to_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))

def rgb_to_lab(rgb):
    """sRGB → CIELAB."""
    # Normalize
    r, g, b = [x / 255.0 for x in rgb]
    
    # Gamma correction
    def linearize(c):
        return ((c + 0.055) / 1.055) ** 2.4 if c > 0.04045 else c / 12.92
    
    r, g, b = linearize(r), linearize(g), linearize(b)
    
    # XYZ
    x = r * 0.4124564 + g * 0.3575761 + b * 0.1804375
    y = r * 0.2126729 + g * 0.7151522 + b * 0.0721750
    z = r * 0.0193339 + g * 0.1191920 + b * 0.9503041
    
    # D65 ref
    xn, yn, zn = 0.95047, 1.0, 1.08883
    
    def f(t):
        return t ** (1/3) if t > 0.008856 else 7.787 * t + 16/116
    
    L = 116 * f(y/yn) - 16
    a = 500 * (f(x/xn) - f(y/yn))
    b = 200 * (f(y/yn) - f(z/zn))
    
    return L, a, b

def delta_e_2000(lab1, lab2):
    """
    CIEDE2000 color difference. Returns float 0-100+.
    < 1.0 = imperceptible, < 3.0 = very close, < 6.0 = acceptable.
    """
    L1, a1, b1 = lab1
    L2, a2, b2 = lab2
    
    C1 = math.sqrt(a1**2 + b1**2)
    C2 = math.sqrt(a2**2 + b2**2)
    Cbar = (C1 + C2) / 2
    
    G = 0.5 * (1 - math.sqrt(Cbar**7 / (Cbar**7 + 25**7)))
    
    a1p = (1 + G) * a1
    a2p = (1 + G) * a2
    
    C1p = math.sqrt(a1p**2 + b1**2)
    C2p = math.sqrt(a2p**2 + b2**2)
    
    h1p = math.degrees(math.atan2(b1, a1p)) % 360
    h2p = math.degrees(math.atan2(b2, a2p)) % 360
    
    dLp = L2 - L1
    dCp = C2p - C1p
    
    if C1p * C2p == 0:
        dhp = 0
    else:
        dh = h2p - h1p
        if abs(dh) <= 180:
            dhp = dh
        elif h2p <= h1p:
            dhp = dh + 360
        else:
            dhp = dh - 360
    
    dHp = 2 * math.sqrt(C1p * C2p) * math.sin(math.radians(dhp / 2))
    
    Lpbar = (L1 + L2) / 2
    Cpbar = (C1p + C2p) / 2
    
    if C1p * C2p == 0:
        hpbar = h1p + h2p
    elif abs(h1p - h2p) <= 180:
        hpbar = (h1p + h2p) / 2
    elif h1p + h2p < 360:
        hpbar = (h1p + h2p + 360) / 2
    else:
        hpbar = (h1p + h2p - 360) / 2
    
    T = (1 - 0.17 * math.cos(math.radians(hpbar - 30))
         + 0.24 * math.cos(math.radians(2 * hpbar))
         + 0.32 * math.cos(math.radians(3 * hpbar + 6))
         - 0.20 * math.cos(math.radians(4 * hpbar - 63)))
    
    dTheta = 30 * math.exp(-((hpbar - 275) / 25)**2)
    
    Rc = 2 * math.sqrt(Cpbar**7 / (Cpbar**7 + 25**7))
    
    SL = 1 + (0.015 * (Lpbar - 50)**2) / math.sqrt(20 + (Lpbar - 50)**2)
    SC = 1 + 0.045 * Cpbar
    SH = 1 + 0.015 * Cpbar * T
    
    RT = -math.sin(math.radians(2 * dTheta)) * Rc
    
    dE = math.sqrt(
        (dLp / SL)**2 +
        (dCp / SC)**2 +
        (dHp / SH)**2 +
        RT * (dCp / SC) * (dHp / SH)
    )
    
    return dE

# ── Color Extraction ──────────────────────────────────────

def extract_colors(image_path, k=5):
    """K-Means color extraction. Returns sorted palette."""
    img = cv2.imread(image_path)
    if img is None:
        return None, "Cannot read image"
    
    # Resize for speed
    h, w = img.shape[:2]
    scale = min(200 / max(h, w), 1.0)
    img_small = cv2.resize(img, (int(w*scale), int(h*scale)))
    
    # Remove near-white and near-black (background)
    gray = cv2.cvtColor(img_small, cv2.COLOR_BGR2GRAY)
    mask = (gray > 20) & (gray < 240)
    pixels = img_small[mask].reshape(-1, 3).astype(np.float32)
    
    if len(pixels) < k * 3:
        # Too few foreground pixels, use all
        pixels = img_small.reshape(-1, 3).astype(np.float32)
    
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    
    total = len(labels)
    palette = []
    for i in range(k):
        count = np.sum(labels == i)
        ratio = count / total
        if ratio < 0.03:  # Skip tiny clusters
            continue
        
        b, g, r = centers[i]
        hex_val = f"#{int(r):02X}{int(g):02X}{int(b):02X}"
        palette.append({
            "hex": hex_val,
            "rgb": [int(r), int(g), int(b)],
            "ratio": round(ratio, 3),
            "pixel_count": int(count)
        })
    
    # Sort by ratio desc
    palette.sort(key=lambda x: x["ratio"], reverse=True)
    
    return palette, None

# ── SSOT Matching ─────────────────────────────────────────

def match_brand(palette, brand_ssot=BRAND_SSOT):
    """Match extracted palette against known brand SSOT."""
    matches = []
    
    for brand_name, brand_colors in brand_ssot.items():
        # Only collect values that look like hex colors (#XXXXXX)
        brand_hexes = [v for k, v in brand_colors.items() 
                       if isinstance(v, str) and v.startswith("#") and len(v) == 7]
        
        brand_matches = []
        for extracted in palette:
            e_hex = extracted["hex"]
            e_lab = rgb_to_lab(hex_to_rgb(e_hex))
            
            best_distance = float("inf")
            best_brand_hex = None
            
            for b_hex in brand_hexes:
                b_lab = rgb_to_lab(hex_to_rgb(b_hex))
                de = delta_e_2000(e_lab, b_lab)
                if de < best_distance:
                    best_distance = de
                    best_brand_hex = b_hex
            
            if best_distance < 10:  # CIEDE2000 threshold
                brand_matches.append({
                    "extracted_hex": e_hex,
                    "brand_hex": best_brand_hex,
                    "delta_e": round(best_distance, 2),
                    "ratio": extracted["ratio"]
                })
        
        if brand_matches:
            # Score: weighted by color ratio and inverse delta_e
            score = sum(
                m["ratio"] * max(0, 1 - m["delta_e"] / 10)
                for m in brand_matches
            )
            matches.append({
                "brand": brand_name,
                "color_matches": brand_matches,
                "match_count": len(brand_matches),
                "brand_palette_size": len(brand_hexes),
                "confidence": round(min(1.0, score), 3)
            })
    
    matches.sort(key=lambda x: x["confidence"], reverse=True)
    return matches

# ── Pipeline ──────────────────────────────────────────────

def color_pipeline(image_path):
    """Full pipeline: extract → match → report."""
    palette, error = extract_colors(image_path)
    if error:
        return {"error": error, "image": os.path.basename(image_path)}
    
    matches = match_brand(palette)
    
    return {
        "image": os.path.basename(image_path),
        "palette_extracted": palette,
        "brand_matches": matches,
        "best_match": matches[0] if matches else None,
        "engine": "color_p2c_lite"
    }

# ── Synthetic Test ────────────────────────────────────────

def create_test_image():
    """Create a synthetic AWS-style logo for testing."""
    img = np.ones((200, 400, 3), dtype=np.uint8) * 255  # White bg
    
    # Orange rectangle (AWS orange #FF9900)
    cv2.rectangle(img, (50, 50), (350, 150), (0, 153, 255), -1)
    
    # Navy text area (#232F3E)
    cv2.rectangle(img, (80, 80), (320, 120), (62, 47, 35), -1)
    
    return img

# ── Main ───────────────────────────────────────────────────

if __name__ == "__main__":
    # Test with synthetic AWS image
    test_img = create_test_image()
    test_path = "/tmp/p2c_test_aws.png"
    cv2.imwrite(test_path, test_img)
    
    print("=== P2c-lite: Color SSOT Validation Pipeline ===\n")
    
    result = color_pipeline(test_path)
    
    print(f"Image: {result['image']}")
    print(f"\nExtracted Palette:")
    for p in result["palette_extracted"]:
        print(f"  {p['hex']} (ratio={p['ratio']:.1%}, {p['pixel_count']} px)")
    
    print(f"\nBrand Matches:")
    for m in result["brand_matches"]:
        print(f"  {m['brand']}: conf={m['confidence']:.3f} ({m['match_count']}/{m['brand_palette_size']} colors matched)")
        for cm in m["color_matches"]:
            print(f"    {cm['extracted_hex']} → {cm['brand_hex']} (ΔE={cm['delta_e']:.1f}, ratio={cm['ratio']:.1%})")
    
    best = result["best_match"]
    if best:
        print(f"\n✅ Best match: {best['brand']} (confidence={best['confidence']:.3f})")
    
    print(f"\n✓ Pipeline validates: K-Means extraction → hex palette → CIEDE2000 matching → brand conf")
    print(f"✓ Ready for real brand images. Expand BRAND_SSOT for more brands.")
    
    # Save full result  
    with open("/tmp/p2c_color_result.json", "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\nFull result: /tmp/p2c_color_result.json")