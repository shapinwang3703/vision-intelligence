#!/usr/bin/env python3
"""
Vision Intelligence Pipeline V2 — Gate-Integrated
===================================================
Full pipeline with Confidence Gate:

  Image → OCR(3 engines) + Color(K-Means) + Classification
       → GATE (5 rules)
       → pass → DeepSeek Analysis → Brand SSOT Match → Output
       → flag → DeepSeek Analysis (discounted) → Brand SSOT Match → Output
       → block → "无法识别" + reason → Output

Usage:
  python3 vision_pipeline_v2.py <image_path>
  python3 vision_pipeline_v2.py  # test with Tianfeng logo

This is the production entry point for all image analysis.
"""

import subprocess, json, time, os, hashlib, sys, cv2, numpy as np
from pathlib import Path
import warnings
warnings.warn(
    "vision_pipeline_v2.py is deprecated as a standalone entry point. "
    "Use recognition_pipeline.process_file() instead. "
    "This module is now an internal engine called by the recognition pipeline.",
    DeprecationWarning,
    stacklevel=2,
)

# ── Config ────────────────────────────────────────────────
HERMES_PY = "/usr/local/lib/hermes-agent/venv/bin/python3"
SURYA_CLI = "/usr/local/bin/surya_ocr"
API_URL = "http://23.176.24.81:8080/v1/chat/completions"
MODEL = "DeepSeek-V4-Pro"
PER_CMD_TIMEOUT = 120

# Import local modules
sys.path.insert(0, os.path.dirname(__file__))
from confidence_gate import evaluate_gate, RULES
from color_pipeline import match_brand, BRAND_SSOT

# Load API key
import yaml
with open(os.path.expanduser("~/.hermes/config.yaml")) as f:
    API_KEY = yaml.safe_load(f)["model"]["api_key"]

# ── OCR Runners ───────────────────────────────────────────

def run_paddleocr(img_path, lang="ch"):
    code = (
        "from paddleocr import PaddleOCR\nimport json, sys\n"
        f"ocr = PaddleOCR(lang='{lang}')\n"
        f"result = ocr.predict(sys.argv[1])\n"
        "scores = []; texts = []\n"
        "for r in result:\n"
        "    if isinstance(r, dict):\n"
        "        scores.extend(r.get('rec_scores', []))\n"
        "        texts.extend(r.get('rec_texts', []))\n"
        "conf = sum(scores)/len(scores) if scores else 0.0\n"
        "print(json.dumps({'c':round(conf,4),'n':len(texts),'texts':texts}))\n"
    )
    try:
        r = subprocess.run([HERMES_PY, "-c", code, img_path],
                          capture_output=True, text=True, timeout=PER_CMD_TIMEOUT)
        for line in r.stdout.strip().split("\n"):
            try:
                d = json.loads(line)
                if "c" in d:
                    return d["c"], d["n"], d.get("texts", [])
            except: pass
    except: pass
    return 0.0, 0, []

def run_tesseract(img_path):
    code = (
        "from PIL import Image\nimport pytesseract, json, sys, numpy as np\n"
        f"img = Image.open(sys.argv[1]).convert('RGB')\n"
        "data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT, config='--psm 6 -l chi_sim+eng')\n"
        "confs = [c/100.0 for c in data['conf'] if c > 0]\n"
        "texts = [t for t in data['text'] if t.strip()]\n"
        "c = round(float(np.mean(confs)), 4) if confs else 0.0\n"
        "print(json.dumps({'c':c,'n':len(texts),'texts':texts}))\n"
    )
    try:
        r = subprocess.run([HERMES_PY, "-c", code, img_path],
                          capture_output=True, text=True, timeout=60)
        for line in r.stdout.strip().split("\n"):
            try:
                d = json.loads(line)
                if "c" in d:
                    return d["c"], d["n"], d.get("texts", [])
            except: pass
    except: pass
    return 0.0, 0, []

def run_surya(img_path):
    h = hashlib.md5(img_path.encode()).hexdigest()[:8]
    out_dir = f"/tmp/surya_pipe_{h}"
    try:
        subprocess.run([SURYA_CLI, img_path, "--output_dir", out_dir],
                      capture_output=True, timeout=90)
    except: pass
    
    texts, confs = [], []
    if os.path.exists(out_dir):
        for root, _, files in os.walk(out_dir):
            for f in files:
                if f.endswith(".json"):
                    try:
                        with open(os.path.join(root, f)) as fh:
                            data = json.load(fh)
                        for page in (data.values() if isinstance(data, dict) else [data]):
                            for block in (page if isinstance(page, list) else []):
                                if isinstance(block, dict) and "text_lines" in block:
                                    for tl in block["text_lines"]:
                                        texts.append(tl.get("text", ""))
                                        confs.append(tl.get("confidence", 0))
                    except: pass
    
    conf = round(sum(confs)/len(confs), 4) if confs else 0.0
    return conf, len(texts), texts

# ── Color Extraction ─────────────────────────────────────

def extract_colors(img_path, k=5):
    img = cv2.imread(img_path)
    if img is None:
        return []
    pixels = img.reshape(-1, 3).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    total = len(labels)
    
    palette = []
    for i in range(k):
        count = np.sum(labels == i)
        ratio = count / total
        if ratio < 0.02:
            continue
        b, g, r = centers[i]
        hex_val = f"#{int(r):02X}{int(g):02X}{int(b):02X}"
        palette.append({"hex": hex_val, "ratio": round(ratio, 3)})
    
    palette.sort(key=lambda x: x["ratio"], reverse=True)
    return palette

# ── LLM Call ──────────────────────────────────────────────

import urllib.request
def call_llm(messages, max_tokens=512):
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": 0.1}
    req = urllib.request.Request(API_URL, data=json.dumps(body).encode(), headers={
        "Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"
    })
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read())["choices"][0]["message"]["content"]

# ── Classification ───────────────────────────────────────

def classify_image(img_path, ocr_texts, color_palette):
    img = cv2.imread(img_path)
    if img is None:
        return "unknown"
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    ed = np.count_nonzero(edges) / (gray.shape[0]*gray.shape[1])
    
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=30,
                                param1=45, param2=30, minRadius=10, maxRadius=60)
    cc = len(circles[0]) if circles is not None else 0
    
    total_texts = sum(len(t) for t in ocr_texts)
    
    if (ed > 0.06 and cc >= 3) or ed > 0.15:
        return "topology"
    if len(color_palette) <= 2 and total_texts <= 3:
        return "logo/icon"
    if total_texts >= 5:
        return "document/screenshot"
    return "mixed"

# ── Main Pipeline ────────────────────────────────────────

def analyze_image(img_path):
    if not os.path.exists(img_path):
        return {"error": f"File not found: {img_path}"}
    
    t_start = time.time()
    img_name = os.path.basename(img_path)
    
    # ── Stage 1: Extraction ──
    print(f"[Pipeline] Stage 1: Extraction — {img_name}")
    
    paddle_conf, paddle_n, paddle_texts = run_paddleocr(img_path, "ch")
    tess_conf, tess_n, tess_texts = run_tesseract(img_path)
    surya_conf, surya_n, surya_texts = run_surya(img_path)
    
    color_palette = extract_colors(img_path)
    
    print(f"  OCR: paddle(c={paddle_conf:.3f},n={paddle_n}) "
          f"surya(c={surya_conf:.3f},n={surya_n}) "
          f"tess(c={tess_conf:.3f},n={tess_n})")
    print(f"  Color: {len(color_palette)} clusters, dominant={color_palette[0]['hex'] if color_palette else 'none'}")
    
    # Collect unique texts
    all_texts = set()
    for t in paddle_texts + tess_texts + surya_texts:
        t = str(t).strip()
        if t and len(t) > 1:
            all_texts.add(t)
    
    img_type = classify_image(img_path, [paddle_texts, tess_texts, surya_texts], color_palette)
    print(f"  Type: {img_type}")
    
    # ── Stage 2: GATE ──
    print(f"\n[Pipeline] Stage 2: GATE")
    ocr_results = [
        {"engine": "paddleocr", "conf": paddle_conf, "text_count": paddle_n},
        {"engine": "surya_ocr", "conf": surya_conf, "text_count": surya_n},
        {"engine": "tesseract", "conf": tess_conf, "text_count": tess_n},
    ]
    gate = evaluate_gate(ocr_results, color_palette)
    
    decision = gate["decision"]
    print(f"  Decision: {decision.upper()}")
    print(f"  Rules: {gate['active_rules']}")
    print(f"  Risk: {gate['risk_level']}")
    
    if decision == "block":
        elapsed = int((time.time() - t_start) * 1000)
        return {
            "status": "blocked",
            "gate": gate,
            "image": img_name,
            "type": img_type,
            "colors": color_palette,
            "ocr_summary": {
                "paddleocr": {"conf": paddle_conf, "n": paddle_n},
                "surya_ocr": {"conf": surya_conf, "n": surya_n},
                "tesseract": {"conf": tess_conf, "n": tess_n},
            },
            "texts_found": list(all_texts),
            "time_ms": elapsed,
            "message": gate["summary"]
        }
    
    # ── Stage 3: DeepSeek Analysis ──
    multiplier = gate.get("confidence_multiplier", 1.0)
    
    if multiplier and multiplier < 1.0:
        print(f"  ⚠️ Confidence discounted: ×{multiplier}")
    
    print(f"\n[Pipeline] Stage 3: DeepSeek Analysis")
    
    # Build prompt — include GATE warnings if flagged
    gate_note = ""
    if gate["active_rules"]:
        gate_note = f"\n⚠️ GATE WARNINGS: {gate['summary']}\nAdjust confidence accordingly.\n"
    
    prompt = (
        f"Analyze this image's content based on extracted data. {gate_note}\n"
        f"IMAGE TYPE: {img_type}\n"
        f"EXTRACTED TEXT ({len(all_texts)} blocks): {json.dumps(list(all_texts)[:20], ensure_ascii=False)}\n"
        f"COLOR PALETTE: {json.dumps(color_palette[:3], ensure_ascii=False)}\n"
        f"OCR QUALITY: paddle={paddle_conf:.2f}, surya={surya_conf:.2f}, tesseract={tess_conf:.2f}\n\n"
        "If text is empty or mostly gibberish, say 'Unable to determine content from OCR'. "
        "Do NOT fabricate text. Respond in Chinese, concise."
    )
    
    llm_response = call_llm([{"role": "user", "content": prompt}])
    print(f"  Response preview: {llm_response[:150]}...")
    
    # ── Stage 4: Brand SSOT Match ──
    print(f"\n[Pipeline] Stage 4: Brand SSOT Match")
    brand_matches = match_brand(color_palette)
    
    if brand_matches:
        top = brand_matches[0]
        print(f"  Best match: {top['brand']} (conf={top['confidence']:.3f})")
        # Add industry context
        brand_info = BRAND_SSOT.get(top["brand"], {})
        industry = brand_info.get("industry", "unknown")
        context = brand_info.get("context", {})
        print(f"  Industry: {industry}")
    else:
        top = None
        industry = None
        context = None
        print(f"  No brand match")
    
    # ── Final ──
    elapsed = int((time.time() - t_start) * 1000)
    
    result = {
        "status": "ok",
        "image": img_name,
        "type": img_type,
        "gate": gate,
        "texts_found": list(all_texts),
        "colors": color_palette,
        "llm_analysis": llm_response,
        "brand_match": {
            "name": top["brand"] if top else None,
            "confidence": top["confidence"] if top else 0,
            "industry": industry,
            "context": context
        } if top else None,
        "ocr_summary": {
            "paddleocr": {"conf": paddle_conf, "texts": paddle_n},
            "surya_ocr": {"conf": surya_conf, "texts": surya_n},
            "tesseract": {"conf": tess_conf, "texts": tess_n},
        },
        "time_ms": elapsed
    }
    
    print(f"\n  ✅ Pipeline complete in {elapsed}ms")
    return result


# ── CLI ───────────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) > 1:
        img_path = sys.argv[1]
    else:
        # Default: test with Tianfeng logo
        img_path = "/tmp/tianfeng_1to1_v3.png"
        if not os.path.exists(img_path):
            # Try other variants
            for f in os.listdir("/tmp"):
                if "tianfeng" in f.lower() and f.endswith(".png"):
                    img_path = f"/tmp/{f}"
                    break
    
    result = analyze_image(img_path)
    
    # Print readable summary
    print(f"\n{'='*55}")
    print(f"PIPELINE RESULT")
    print(f"{'='*55}")
    print(f"Status:    {result.get('status', 'unknown')}")
    print(f"Gate:      {result.get('gate', {}).get('decision', '?')}")
    print(f"Type:      {result.get('type', '?')}")
    print(f"Colors:    {len(result.get('colors', []))} clusters")
    if result.get('colors'):
        for c in result['colors'][:3]:
            print(f"           {c['hex']} ({c['ratio']:.1%})")
    print(f"Texts:     {len(result.get('texts_found', []))} blocks")
    if result.get('brand_match'):
        bm = result['brand_match']
        print(f"Brand:     {bm['name']} (conf={bm['confidence']:.3f})")
        print(f"Industry:  {bm.get('industry', '?')}")
    print(f"Time:      {result.get('time_ms', '?')}ms")
    
    # Save
    out_path = f"/tmp/pipeline_result_{os.path.basename(img_path)}.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\nFull result: {out_path}")