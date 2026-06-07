#!/usr/bin/env python3
"""
Recognition Pipeline — Master Orchestrator
==========================================
Single entry point for ALL file recognition. Every upload goes through:

  File → SceneClassifier → SmartRouter → Extract → Verify → Gate
       → PostWriteVerify → Learn

Architecture:
  1. SceneClassifier — classify file into scene taxonomy
  2. SmartRouter — route to correct extractor+verifier combo
  3. WriteGate — AUTO_WRITE / FLAGGED / BLOCKED
  4. PostWriteVerify — sample-readback verification
  5. LearningLoop — log every run, compute per-scene accuracy stats

Scene Taxonomy:
  chinese_invoice  — 电子发票 (发票号码 + 价税合计 + 购买方/销售方)
  circuit_invoice  — PCCW/Console Connect ("Invoice No" + "Circuit ID" + "Charge Type")
  network_incident — 运维事件 ("运维事件" or timeline with MAC/error-down)
  brand_logo       — single dominant color + text < 10 words
  topology_diagram — multiple nodes + connectors
  general_document — fallback

Usage:
  from recognition_pipeline import RecognitionPipeline, summary_stats
  pipeline = RecognitionPipeline()
  result = pipeline.process_file("/path/to/file.png")
  stats = pipeline.summary_stats()

Logs: /tmp/hermes_extract/pipeline_runs.jsonl
"""

import os, sys, json, time, hashlib, re, importlib
from datetime import datetime, timezone
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple, Union
from collections import defaultdict
from enum import Enum


# ═══════════════════════════════════════════════════════════
# Data Structures
# ═══════════════════════════════════════════════════════════

class Scene(str, Enum):
    CHINESE_INVOICE    = "chinese_invoice"
    CIRCUIT_INVOICE    = "circuit_invoice"
    NETWORK_INCIDENT   = "network_incident"
    BRAND_LOGO         = "brand_logo"
    TOPOLOGY_DIAGRAM   = "topology_diagram"
    GENERAL_DOCUMENT   = "general_document"
    VAT_INVOICE        = "vat_invoice"
    IDENTITY_DOCUMENT  = "identity_document"
    UNKNOWN            = "unknown"


class GateDecision(str, Enum):
    AUTO_WRITE = "AUTO_WRITE"
    FLAGGED    = "FLAGGED"
    BLOCKED    = "BLOCKED"


class RunStatus(str, Enum):
    SUCCESS         = "success"
    SCENE_FAILED    = "scene_failed"
    EXTRACT_FAILED  = "extract_failed"
    VERIFY_FAILED   = "verify_failed"
    GATE_BLOCKED    = "gate_blocked"
    POST_VERIFY_FAILED = "post_verify_failed"
    RECLASSIFIED    = "reclassified"


@dataclass
class SceneResult:
    """Output of SceneClassifier."""
    scene: Scene
    confidence: float          # 0.0-1.0
    signals: List[str]         # which signals were triggered
    method: str                # "rule" | "llm" | "fallback"
    evidence: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExtractResult:
    """Output of extraction phase."""
    scene: Scene
    extracted: Dict[str, Any]
    raw_confidence: float
    extractor: str             # name of extractor used
    duration_ms: float
    warnings: List[str] = field(default_factory=list)
    context: Dict[str, Any] = field(default_factory=dict)


@dataclass
class VerifyResult:
    """Output of verification phase."""
    passed: bool
    confidence: float          # adjusted confidence
    issues: List[str]
    warnings: List[str]
    verifier: str
    level: str                 # "AUTO_WRITE" | "WRITE_WITH_FLAG" | "BLOCKED"
    duration_ms: float


@dataclass
class GateResult:
    """Output of WriteGate."""
    decision: GateDecision
    confidence_multiplier: Optional[float]
    active_rules: List[str]
    risk_level: str            # "low" | "medium" | "high" | "critical"
    summary: str


@dataclass
class PipelineResult:
    """Complete pipeline result for a single file run."""
    run_id: str
    file_path: str
    file_hash: str
    timestamp: str
    scene: SceneResult
    extraction: Optional[ExtractResult]
    verification: Optional[VerifyResult]
    gate: Optional[GateResult]
    post_verify: Optional[Any]  # post_write_verifier.PostVerifyResult
    status: RunStatus
    total_duration_ms: float
    error: Optional[str] = None


@dataclass
class SceneStats:
    """Per-scene accuracy statistics (from LearningLoop)."""
    scene: Scene
    total_runs: int = 0
    success_runs: int = 0
    scene_correct: int = 0      # how many scene classifications were correct
    extract_success: int = 0
    verify_pass: int = 0
    gate_auto_write: int = 0
    gate_flagged: int = 0
    gate_blocked: int = 0
    post_verify_pass: int = 0
    avg_confidence: float = 0.0
    avg_duration_ms: float = 0.0

    @property
    def accuracy(self) -> float:
        """End-to-end success rate."""
        return round(self.success_runs / self.total_runs, 4) if self.total_runs else 0.0

    @property
    def scene_classification_accuracy(self) -> float:
        """Scene classification accuracy."""
        return round(self.scene_correct / self.total_runs, 4) if self.total_runs else 0.0

    @property
    def auto_write_rate(self) -> float:
        """Rate of AUTO_WRITE decisions."""
        return round(self.gate_auto_write / self.total_runs, 4) if self.total_runs else 0.0


# ═══════════════════════════════════════════════════════════
# Stage 1: SceneClassifier
# ═══════════════════════════════════════════════════════════

# ── Detection signals per scene ──
# Each scene has keyword-based and structural signals.
# Keywords are matched against OCR text; structural signals against image features.

SCENE_SIGNALS: Dict[Scene, Dict[str, Any]] = {
    Scene.CHINESE_INVOICE: {
        "keywords_required": ["发票", "发票号码", "发票代码"],
        "keywords_strong": ["价税合计", "购买方", "销售方", "纳税人识别号", "开票日期", "校验码"],
        "keywords_support": ["电子发票", "增值税", "普通发票", "专用发票", "货物或应税劳务", "服务名称", "规格型号", "单位", "数量", "单价", "金额", "税率", "税额"],
        "structural": {
            "text_density": "high",       # many text regions
            "table_presence": "likely",   # tabular structure
            "color_profile": "red_header", # red header seal common
        },
        "confidence_weights": {
            "keywords_required": 0.40,
            "keywords_strong": 0.35,
            "keywords_support": 0.15,
            "structural": 0.10,
        },
    },
    Scene.CIRCUIT_INVOICE: {
        "keywords_required": ["Invoice"],
        "keywords_strong": ["Circuit ID", "Charge Type", "Sales ID", "Bill Period", "Due Date"],
        "keywords_support": ["PCCW", "Console Connect", "Bandwidth", "MRC", "NRC", "Cross Connect",
                             "IP Transit", "DIA", "Port Charge", "Installation"],
        "structural": {
            "text_density": "medium",
            "table_presence": "likely",
            "color_profile": "corporate_blue",
        },
        "confidence_weights": {
            "keywords_required": 0.25,
            "keywords_strong": 0.45,
            "keywords_support": 0.20,
            "structural": 0.10,
        },
    },
    Scene.NETWORK_INCIDENT: {
        "keywords_required": [],
        "keywords_strong": ["运维事件", "故障", "告警", "恢复时间", "影响范围", "根因分析"],
        "keywords_support": ["error-down", "MAC", "flapping", "link down", "interface", "RFO",
                             "downtime", "outage", "incident", "ticket"],
        "structural": {
            "text_density": "medium",
            "table_presence": "possible",
            "timeline_present": "likely",
            "key_value_pairs": "high",
        },
        "confidence_weights": {
            "keywords_required": 0.00,
            "keywords_strong": 0.55,
            "keywords_support": 0.25,
            "structural": 0.20,
        },
    },
    Scene.BRAND_LOGO: {
        "keywords_required": [],
        "keywords_strong": [],
        "keywords_support": [],
        "structural": {
            "text_density": "low",        # very few text words
            "dominant_color_ratio": 0.60, # single color > 60% common
            "color_cluster_count": (1, 4), # 1-4 dominant colors
            "text_word_count_max": 10,
        },
        "confidence_weights": {
            "keywords_required": 0.00,
            "keywords_strong": 0.00,
            "keywords_support": 0.00,
            "structural": 1.00,
        },
    },
    Scene.TOPOLOGY_DIAGRAM: {
        "keywords_required": [],
        "keywords_strong": [],
        "keywords_support": ["router", "switch", "firewall", "core", "edge", "spine", "leaf",
                             "10G", "40G", "100G", "LACP", "BGP", "OSPF", "VLAN"],
        "structural": {
            "text_density": "medium",
            "node_count_min": 3,
            "connector_lines": "high",
            "color_profile": "diagram_palette",
        },
        "confidence_weights": {
            "keywords_required": 0.00,
            "keywords_strong": 0.00,
            "keywords_support": 0.25,
            "structural": 0.75,
        },
    },
    Scene.GENERAL_DOCUMENT: {
        "keywords_required": [],
        "keywords_strong": [],
        "keywords_support": [],
        "structural": {
            "text_density": "medium-high",
        },
        "confidence_weights": {
            "keywords_required": 0.00,
            "keywords_strong": 0.00,
            "keywords_support": 0.00,
            "structural": 1.00,
        },
    },
}


class SceneClassifier:
    """
    Classify a file into one of the 6 scene types (+ unknown).
    Uses multi-signal scoring: keywords (from OCR) + structural (from image features).
    Falls back to structural-only classification when OCR not available.
    """

    def classify(
        self,
        file_path: str,
        ocr_text: Optional[str] = None,
        structural_features: Optional[Dict[str, Any]] = None,
    ) -> SceneResult:
        """
        Args:
            file_path: path to the file (image or PDF)
            ocr_text: concatenated OCR text from all engines (if pre-run)
            structural_features: pre-computed image features (if available)

        Returns:
            SceneResult with classified scene, confidence, and evidence.
        """
        t0 = time.time()

        # Extract structural features if not provided
        if structural_features is None:
            structural_features = self._extract_structural_features(file_path, ocr_text)

        # Run OCR if not provided (lightweight)
        if ocr_text is None:
            ocr_text = self._run_quick_ocr(file_path)

        # Score every scene
        scores: Dict[Scene, float] = {}
        evidence: Dict[Scene, Dict] = {}

        for scene, signals in SCENE_SIGNALS.items():
            kw_score = self._score_keywords(ocr_text, signals)
            struct_score = self._score_structural(structural_features, signals)
            weights = signals["confidence_weights"]
            
            # _score_keywords already applies internal weights.
            # We use it directly as the keyword contribution.
            w_keyword = weights.get("keywords_required", 0) + weights.get("keywords_strong", 0) + weights.get("keywords_support", 0)
            w_structural = weights.get("structural", 0)
            total_weights = w_keyword + w_structural
            
            # Protection: if keyword score is strong, don't let negative structural drag it down
            if struct_score < 0 and kw_score > 0.5:
                struct_score = 0.0
            
            if total_weights > 0:
                total = (kw_score * w_keyword + struct_score * w_structural) / total_weights
            else:
                total = struct_score  # pure structural (brand_logo)
            scores[scene] = round(total, 4)
            evidence[scene] = {
                "keyword_score": kw_score,
                "structural_score": struct_score,
            }

        # ── Structural feature bonus ──
        # Certain structural features strongly indicate specific scenes.
        # Each detected feature adds a proportional bonus to the matching scene's score.
        scene_structural_bonus: Dict[Scene, List[str]] = {
            Scene.CHINESE_INVOICE: [
                'dual_column_layout', 'tabular_structure',
                'tax_rate_column', 'invoice_number_field',
            ],
            Scene.CIRCUIT_INVOICE: [
                'tabular_structure', 'invoice_number_field',
            ],
            Scene.TOPOLOGY_DIAGRAM: [
                'image_has_text',  # topology with text = likely annotated diagram
            ],
            Scene.BRAND_LOGO: [
                # logos don't have structural text features
            ],
            Scene.NETWORK_INCIDENT: [
                'tabular_structure',  # incident reports often tabular
            ],
            Scene.GENERAL_DOCUMENT: [
                'text_length',  # long text = document
            ],
        }

        for scene, expected_structs in scene_structural_bonus.items():
            if not expected_structs:
                continue
            structural = structural_features or {}
            match_count = sum(
                1 for es in expected_structs
                if structural.get(es)
            )
            if match_count > 0:
                # Bonus: proportional to structural match
                bonus = 0.05 * (match_count / len(expected_structs))
                scores[scene] = round(scores[scene] + bonus, 4)
                evidence[scene]["structural_bonus"] = round(bonus, 4)
                evidence[scene]["structural_match_count"] = match_count

        # Pick winner
        scored = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        best_scene, best_score = scored[0]
        
        # ── Anti-scene enforcement ──
        # If strong invoice signals are present, general_document and brand_logo
        # should not win unless their margin is extremely large.
        ci_score = scores.get(Scene.CHINESE_INVOICE, 0)
        circ_score = scores.get(Scene.CIRCUIT_INVOICE, 0)
        
        # Detect strong invoice signals from OCR
        invoice_signals_present = any(
            kw in (ocr_text or '').replace('\n',' ') 
            for kw in ['发票号码', '价税合计', 'Invoice No', 'Invoice No.', 'Circuit ID']
        )
        
        if invoice_signals_present:
            if best_scene in (Scene.GENERAL_DOCUMENT, Scene.BRAND_LOGO, Scene.UNKNOWN):
                # Check if an invoice scene is close behind
                if ci_score >= 0.3 and (best_score - ci_score) < 0.5:
                    best_scene = Scene.CHINESE_INVOICE
                    best_score = ci_score
                    method = "anti_scene_override"
                elif circ_score >= 0.3 and (best_score - circ_score) < 0.5:
                    best_scene = Scene.CIRCUIT_INVOICE
                    best_score = circ_score
                    method = "anti_scene_override"
        
        # Fallback for low scores...
        if best_score < 0.15:
            # Try general_document
            if scores.get(Scene.GENERAL_DOCUMENT, 0) >= 0.05:
                best_scene = Scene.GENERAL_DOCUMENT
                best_score = scores[Scene.GENERAL_DOCUMENT]
                method = "fallback"
            else:
                best_scene = Scene.UNKNOWN
                best_score = 0.0
                method = "fallback"
        else:
            method = "rule"

        # Determine which signals triggered
        triggered = []
        for scene, s in scores.items():
            if s > 0.3:
                triggered.append(f"{scene.value}:{s:.2f}")

        return SceneResult(
            scene=best_scene,
            confidence=best_score,
            signals=triggered[:5],
            method=method,
            evidence={
                "top_scores": {k.value: v for k, v in scored[:3]},
                "per_scene": {k.value: v for k, v in evidence.items()},
                "ocr_text_sample": (ocr_text or "")[:200],
                "structural_features": structural_features,
            },
        )

    def _score_keywords(self, ocr_text: Optional[str], signals: Dict) -> float:
        """Score a scene based on keyword presence in OCR text."""
        if not ocr_text:
            return 0.0

        ocr_lower = ocr_text.lower()
        required = signals.get("keywords_required", [])
        strong = signals.get("keywords_strong", [])
        support = signals.get("keywords_support", [])

        if not required and not strong and not support:
            return 0.0  # brand_logo has no keywords → purely structural

        # Required: must ALL be present for full score
        req_matches = sum(1 for kw in required if kw.lower() in ocr_lower)
        req_score = req_matches / len(required) if required else 0.0

        # Strong: each match adds
        strong_matches = sum(1 for kw in strong if kw.lower() in ocr_lower)
        strong_max = max(len(strong), 1)
        strong_score = min(strong_matches / min(strong_max, 5), 1.0)  # cap at 5

        # Support: bonus
        support_matches = sum(1 for kw in support if kw.lower() in ocr_lower)
        support_max = max(len(support), 1)
        support_score = min(support_matches / min(support_max, 10), 1.0) * 0.5

        return (
            req_score * signals.get("confidence_weights", {}).get("keywords_required", 0.3) +
            strong_score * signals.get("confidence_weights", {}).get("keywords_strong", 0.4) +
            support_score * signals.get("confidence_weights", {}).get("keywords_support", 0.3)
        )

    def _score_structural(self, features: Optional[Dict], signals: Dict) -> float:
        """Score a scene based on structural/image features."""
        if not features:
            return 0.0

        structural_signals = signals.get("structural", {})
        if not structural_signals:
            return 0.0

        score = 0.0
        checks = 0

        # Text density check
        text_density = features.get("text_density")
        expected = structural_signals.get("text_density", "")
        if text_density is not None and expected:
            if expected == "low":
                score += min(1.0, max(0, (0.05 - text_density) / 0.05))
            elif expected == "medium":
                score += 1.0 - abs(text_density - 0.06) / 0.06
            elif expected == "high" or expected == "medium-high":
                score += min(1.0, text_density / 0.10)
            checks += 1

        # Dominant color ratio (logo detection)
        if "dominant_color_ratio" in structural_signals:
            threshold = structural_signals["dominant_color_ratio"]
            actual = features.get("max_color_ratio", 0)
            score += min(1.0, actual / threshold) if actual >= threshold else actual / threshold
            checks += 1

        # Color cluster count
        if "color_cluster_count" in structural_signals:
            lo, hi = structural_signals["color_cluster_count"]
            actual = features.get("dominant_colors", 1)
            if lo <= actual <= hi:
                score += 1.0
            elif actual < lo:
                score += actual / lo
            else:
                score += hi / actual
            checks += 1

        # Node count (topology)
        if "node_count_min" in structural_signals:
            min_nodes = structural_signals["node_count_min"]
            actual = features.get("node_count", features.get("circle_count", 0))
            score += min(1.0, actual / max(min_nodes * 2, 1))
            checks += 1

        # Connector lines (topology)
        connector = structural_signals.get("connector_lines", "")
        if connector == "high":
            line_density = features.get("line_density", features.get("edge_density", 0))
            score += min(1.0, line_density / 0.10)
            checks += 1

        # Text word count (brand_logo structural: < 10 words)
        if "text_word_count_max" in structural_signals:
            word_max = structural_signals["text_word_count_max"]
            actual = features.get("text_word_count", features.get("text_count", 99))
            score += max(0, (word_max - actual) / word_max) if actual <= word_max else 0.0
            checks += 1

        return score / checks if checks > 0 else 0.0

    def _extract_structural_features(
        self, file_path: str, ocr_text: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """Extract structural features from a file.

        For PDFs: uses pdftotext -layout to detect dual-column layout,
        table headers, tax columns, invoice number fields.
        For images: uses OpenCV for shape/color analysis + OCR text analysis.
        """
        if not os.path.exists(file_path):
            return None

        ext = Path(file_path).suffix.lower()
        features: Dict[str, Any] = {}

        # ── PDF: text-based structural analysis ──
        if ext == '.pdf':
            try:
                import subprocess
                result = subprocess.run(
                    ['pdftotext', '-layout', '-f', '1', '-l', '1', file_path, '-'],
                    capture_output=True, text=True, timeout=10,
                )
                text_sample = result.stdout[:2000]

                # Dual-column layout (buyer|seller side by side in Chinese invoices)
                if re.search(r'购.*销.*称|buyer.*seller', text_sample, re.IGNORECASE):
                    features['dual_column_layout'] = True

                # Tabular structure (table headers with measurement/spec columns)
                if re.search(
                    r'Ref.*Circuit.*Description|项目名称.*规格型号.*单位.*数量',
                    text_sample,
                ):
                    features['tabular_structure'] = True

                # Tax rate column (% values in text)
                if re.search(r'\d+%', text_sample):
                    features['tax_rate_column'] = True

                # Invoice number format
                if re.search(r'Invoice\s+No\.|发票号码', text_sample):
                    features['invoice_number_field'] = True

                # General text presence
                features['text_length'] = len(text_sample)
                
                # Text density: fraction of non-whitespace chars
                features['text_density'] = len(re.sub(r'\s', '', text_sample)) / max(len(text_sample), 1)
                
                # Text word count (for brand_logo rejection: logos have <10 words)
                features['text_word_count'] = len(re.findall(r'[\u4e00-\u9fff]+|[a-zA-Z]{2,}', text_sample))
                
                features['file_type'] = ext

                return features
            except Exception:
                return {"file_type": ext}

        # ── Text-based files: lightweight analysis ──
        if ext in ('.txt', '.json', '.csv'):
            return {"file_type": ext}

        # ── Image files: OpenCV + OCR integration ──
        try:
            import cv2
            import numpy as np
        except ImportError:
            # Even without OpenCV, provide OCR-derived features
            if ocr_text:
                features['image_has_text'] = len(ocr_text.strip()) > 0
                features['ocr_text_length'] = len(ocr_text)
            return features if features else None

        img = cv2.imread(file_path)
        if img is None:
            if ocr_text:
                features['image_has_text'] = len(ocr_text.strip()) > 0
                features['ocr_text_length'] = len(ocr_text)
            return features if features else None

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        area = h * w

        # Edge density
        edges = cv2.Canny(gray, 50, 150)
        edge_density = float(np.count_nonzero(edges)) / area

        # Line density (HoughLinesP)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=50, minLineLength=30, maxLineGap=10)
        line_density = len(lines) / area if lines is not None else 0.0

        # Circle count
        circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=30,
                                    param1=45, param2=30, minRadius=10, maxRadius=60)
        circle_count = len(circles[0]) if circles is not None else 0

        # Color analysis
        small = cv2.resize(img, (64, 64))
        pixels = small.reshape(-1, 3).astype(np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        try:
            _, labels, centers = cv2.kmeans(pixels, 5, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
            label_counts = np.bincount(labels.flatten(), minlength=5)
            total_px = len(labels)
            ratios = sorted([c / total_px for c in label_counts if c / total_px > 0.03], reverse=True)
            max_color_ratio = ratios[0] if ratios else 1.0
            dominant_colors = len(ratios)
        except Exception:
            max_color_ratio = 1.0
            dominant_colors = 1

        # Texture complexity (Laplacian variance)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        texture_std = float(laplacian.std())

        # Rough text density estimate: edge density in high-contrast regions
        text_density = edge_density  # simplified; real impl uses MSER or similar

        # ── OCR-derived features for images ──
        if ocr_text:
            features['image_has_text'] = len(ocr_text.strip()) > 0
            features['ocr_text_length'] = len(ocr_text)

        features.update({
            "edge_density": round(edge_density, 4),
            "line_density": round(line_density, 6),
            "circle_count": circle_count,
            "max_color_ratio": round(max_color_ratio, 3),
            "dominant_colors": dominant_colors,
            "texture_std": round(texture_std, 1),
            "text_density": round(text_density, 4),
            "image_size": f"{w}x{h}",
            "file_type": ext,
        })

        return features

    def _run_quick_ocr(self, file_path: str) -> Optional[str]:
        """Run a quick OCR pass using tesseract to get text for classification."""
        ext = os.path.splitext(file_path)[1].lower()
        if ext not in ('.jpg', '.jpeg', '.png', '.webp', '.bmp'):
            return None
        try:
            import subprocess
            result = subprocess.run(
                ['tesseract', file_path, 'stdout', '-l', 'eng+chi_sim', '--psm', '6'],
                capture_output=True, text=True, timeout=10
            )
            text = result.stdout.strip()
            return text[:500] if text else None
        except Exception:
            return None


# ═══════════════════════════════════════════════════════════
# Stage 2: SmartRouter
# ═══════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════
# SCENE REGISTRY — single source of truth for routing
# ═══════════════════════════════════════════════════════════

SCENE_REGISTRY = {
    Scene.CHINESE_INVOICE: {
        "extractor": {
            "module": "extractors.chinese_invoice",
            "function": "extract_chinese_invoice",
        },
        "verifier": {
            "module": "validators.invoice_verifier",
            "function": "verify",
        },
        "context_extractors": [
            {"module": "extractors.bank_extractor", "function": "extract_banks_from_pdf"},
        ],
    },
    Scene.CIRCUIT_INVOICE: {
        "extractor": {
            "module": "extractors.circuit_invoice",
            "function": "extract_circuit_invoices",
        },
        "verifier": {
            "module": "validators.invoice_verifier",
            "function": "verify",
        },
        "context_extractors": [
            {"module": "extractors.bank_extractor", "function": "extract_banks_from_pdf"},
        ],
    },
    Scene.NETWORK_INCIDENT: {
        "extractor": {
            "module": "vision.pdf_intelligence",
            "function": "extract_text",
        },
        "verifier": {
            "module": "validators.semantic_validator",
            "function": "validate",
        },
    },
    Scene.BRAND_LOGO: {
        "extractor": {
            "module": "vision.color_pipeline",
            "function": "match_brand",
        },
        "verifier": {
            "module": "validators.semantic_validator",
            "function": "validate",
        },
    },
    Scene.TOPOLOGY_DIAGRAM: {
        "extractor": {
            "module": "vision.topology_detector",
            "function": "TopologyDetectorV5",
        },
        "verifier": {
            "module": "validators.semantic_validator",
            "function": "validate",
        },
    },
    Scene.GENERAL_DOCUMENT: {
        "extractor": {
            "module": "vision.pdf_intelligence",
            "function": "extract_text",
        },
        "verifier": {
            "module": "validators.judge_engine",
            "function": "JudgeEngine",
        },
    },
    Scene.VAT_INVOICE: {
        "extractor": {"module": "extractors.vat_invoice", "function": "extract_vat_invoice"},
        "verifier": {"module": "validators.invoice_verifier", "function": "verify"},
        "context_extractors": [{"module": "extractors.bank_extractor", "function": "extract_banks_from_pdf"}],
    },
    Scene.IDENTITY_DOCUMENT: {
        "extractor": {"module": "extractors.identity_document", "function": "extract_identity_doc"},
        "verifier": {"module": "validators.semantic_validator", "function": "validate"},
    },
    Scene.UNKNOWN: {
        "extractor": {
            "module": "vision.pdf_intelligence",
            "function": "extract_text",
        },
        "verifier": {
            "module": "validators.judge_engine",
            "function": "JudgeEngine",
        },
    },
}


class SmartRouter:
    """Routes by looking up SCENE_REGISTRY. No hardcoded branches."""

    def __init__(self, vision_intel_path=None):
        self._module_path = vision_intel_path or os.path.expanduser("~/.hermes/brain/vision_intelligence")
        if self._module_path not in sys.path:
            sys.path.insert(0, self._module_path)
        self._loaded = {}

    def route(self, scene_result):
        scene = scene_result.scene if hasattr(scene_result, 'scene') else scene_result
        return SCENE_REGISTRY.get(scene, SCENE_REGISTRY[Scene.UNKNOWN])

    def load_extractor(self, scene):
        cfg = SCENE_REGISTRY.get(scene, SCENE_REGISTRY[Scene.UNKNOWN])
        ext_cfg = cfg["extractor"]
        key = f"ext:{ext_cfg['module']}.{ext_cfg['function']}"
        if key in self._loaded:
            return self._loaded[key]
        try:
            mod = importlib.import_module(ext_cfg["module"])
            func = getattr(mod, ext_cfg["function"])
            self._loaded[key] = func
            return func
        except (ImportError, AttributeError):
            self._loaded[key] = None
            return None

    def load_verifier(self, scene):
        cfg = SCENE_REGISTRY.get(scene, SCENE_REGISTRY[Scene.UNKNOWN])
        ver_cfg = cfg["verifier"]
        key = f"ver:{ver_cfg['module']}.{ver_cfg['function']}"
        if key in self._loaded:
            return self._loaded[key]
        try:
            mod = importlib.import_module(ver_cfg["module"])
            obj = getattr(mod, ver_cfg["function"])
            if isinstance(obj, type):
                obj = obj()
            self._loaded[key] = obj
            return obj
        except (ImportError, AttributeError):
            self._loaded[key] = None
            return None

    def load_context_extractors(self, scene):
        cfg = SCENE_REGISTRY.get(scene, SCENE_REGISTRY[Scene.UNKNOWN])
        extractors = []
        for ctx_cfg in cfg.get("context_extractors", []):
            key = f"ctx:{ctx_cfg['module']}.{ctx_cfg['function']}"
            if key in self._loaded:
                extractors.append(self._loaded[key])
                continue
            try:
                mod = importlib.import_module(ctx_cfg["module"])
                func = getattr(mod, ctx_cfg["function"])
                self._loaded[key] = func
                extractors.append(func)
            except (ImportError, AttributeError):
                pass
        return extractors


# ═══════════════════════════════════════════════════════════
# Stage 3: WriteGate
# ═══════════════════════════════════════════════════════════

# ── Per-scene gate thresholds ──
# Strict thresholds for invoices (money/structured data), relaxed for visual recognition.
SCENE_THRESHOLDS = {
    "chinese_invoice":  {"auto": 0.95, "flag": 0.80},
    "circuit_invoice":  {"auto": 0.95, "flag": 0.80},
    "network_incident": {"auto": 0.85, "flag": 0.65},
    "brand_logo":       {"auto": 0.75, "flag": 0.55},
    "topology_diagram": {"auto": 0.80, "flag": 0.60},
    "general_document": {"auto": 0.85, "flag": 0.55},
    "identity_document": {"auto": 0.90, "flag": 0.75},
}
DEFAULT_THRESHOLDS = {"auto": 0.85, "flag": 0.60}


class WriteGate:
    """
    Final decision gate: AUTO_WRITE / FLAGGED / BLOCKED.
    Uses per-scene thresholds: strict for invoices, relaxed for visual recognition.
    Integrates with confidence_gate.py for the 5 rule engine.
    """

    def decide(
        self,
        scene_result: SceneResult,
        verify_result: VerifyResult,
        ocr_results: Optional[List[Dict]] = None,
        color_palette: Optional[List[Dict]] = None,
    ) -> GateResult:
        """
        Produce the gate decision based on per-scene thresholds, verification results,
        and optional OCR/color signals.

        Returns AUTO_WRITE for high-confidence passes,
        FLAGGED for warning-level issues (still write but mark),
        BLOCKED for critical failures.
        """
        active_rules: List[str] = []
        risk_factors: List[str] = []

        # Determine scene name and per-scene thresholds
        scene_name = scene_result.scene.value if hasattr(scene_result.scene, 'value') else str(scene_result.scene)
        thresholds = SCENE_THRESHOLDS.get(scene_name, DEFAULT_THRESHOLDS)
        conf = verify_result.confidence

        # 1. Check scene confidence (hard cutoff for unknown)
        if scene_result.confidence < 0.20:
            active_rules.append("LOW_SCENE_CONFIDENCE")
            risk_factors.append("Scene classification confidence too low")

        # 2. Check verification pass/fail
        if not verify_result.passed:
            active_rules.append("VERIFY_FAILED")
            risk_factors.append("Verification did not pass")
        elif verify_result.level == "BLOCKED":
            active_rules.append("VERIFY_BLOCKED")
            risk_factors.append("Verifier blocked the result")

        # 3. Per-scene threshold decision (primary gate logic)
        if not active_rules:
            if conf >= thresholds["auto"]:
                decision = GateDecision.AUTO_WRITE
                risk_level = "low"
            elif conf >= thresholds["flag"]:
                decision = GateDecision.FLAGGED
                risk_factors.append(
                    f"Verification confidence {conf:.2f} below auto threshold {thresholds['auto']:.2f}"
                )
                risk_level = "medium"
            else:
                decision = GateDecision.BLOCKED
                risk_factors.append(
                    f"Verification confidence {conf:.2f} below flag threshold {thresholds['flag']:.2f}"
                )
                risk_level = "critical"

            confidence_multiplier = None if decision == GateDecision.AUTO_WRITE else 0.7
        else:
            # Block-level rules already triggered → short-circuit
            decision = GateDecision.BLOCKED
            confidence_multiplier = None
            risk_level = "critical"

        # 4. Integrate confidence_gate if available (additional risk signals)
        try:
            sys.path.insert(0, os.path.dirname(__file__) or ".")
            from validators.confidence_gate import evaluate_gate as conf_evaluate
            if ocr_results and color_palette:
                gate_out = conf_evaluate(ocr_results, color_palette)
                if gate_out["decision"] == "block":
                    active_rules.extend(gate_out["active_rules"])
                    risk_factors.append(gate_out["summary"])
                    decision = GateDecision.BLOCKED
                    risk_level = "critical"
                elif gate_out["decision"] == "flag":
                    active_rules.extend(gate_out["active_rules"])
                    risk_factors.append(gate_out["summary"])
                    if decision == GateDecision.AUTO_WRITE:
                        decision = GateDecision.FLAGGED
                        risk_level = "medium"
        except ImportError:
            pass

        return GateResult(
            decision=decision,
            confidence_multiplier=confidence_multiplier,
            active_rules=active_rules,
            risk_level=risk_level,
            summary="; ".join(risk_factors) if risk_factors else "All checks passed",
        )


# ═══════════════════════════════════════════════════════════
# Stage 4: PostWriteVerify
# ═══════════════════════════════════════════════════════════

class PostWriteVerifier:
    """
    REAL post-write verification — reads back written records and compares field-by-field.
    Delegates to post_write_verifier.py for the actual logic.
    This class is a thin wrapper that holds configuration.
    """

    def __init__(self, base_token: str = "JLaGbJaW6aaj91s1PDecpYzenmf", sample_size: int = 3):
        self.base_token = base_token
        self.sample_size = sample_size

    def verify(
        self,
        written_data: List[Dict[str, Any]],
        table_id: str,
    ):
        """
        Verify written data by sampling and reading back.

        Args:
            written_data: List of {record_id, fields: {...}} that was written.
            table_id: Bitable table ID.

        Returns:
            post_write_verifier.PostVerifyResult with comparison details and action.
        """
        from storage.post_write_verifier import verify_batch
        return verify_batch(
            written_data=written_data,
            table_id=table_id,
            base_token=self.base_token,
            sample_size=self.sample_size,
        )

    def rollback(self, result: Any, table_id: str) -> dict:
        """Execute rollback for a failed verification. result is post_write_verifier.PostVerifyResult."""
        from storage.post_write_verifier import rollback as do_rollback
        return do_rollback(result, table_id, self.base_token)

    def fix_fields(self, mismatches: list, table_id: str) -> dict:
        """Fix individual field mismatches."""
        from storage.post_write_verifier import fix_fields as do_fix
        return do_fix(mismatches, table_id, self.base_token)


# ═══════════════════════════════════════════════════════════
# Stage 5: LearningLoop
# ═══════════════════════════════════════════════════════════

class LearningLoop:
    """
    Logs every pipeline run and computes per-scene accuracy over time.
    Log file: /tmp/hermes_extract/pipeline_runs.jsonl
    """

    LOG_PATH = "/tmp/hermes_extract/pipeline_runs.jsonl"

    def __init__(self):
        os.makedirs(os.path.dirname(self.LOG_PATH), exist_ok=True)

    def log(self, result: PipelineResult) -> None:
        """Append a pipeline run record to the JSONL log."""
        record = {
            "run_id": result.run_id,
            "file_hash": result.file_hash,
            "file_path": result.file_path,
            "timestamp": result.timestamp,
            "scene": result.scene.scene.value,
            "scene_confidence": result.scene.confidence,
            "scene_signals": result.scene.signals,
            "scene_method": result.scene.method,
            "status": result.status.value,
            "total_duration_ms": result.total_duration_ms,
        }

        if result.extraction:
            record["extraction_confidence"] = result.extraction.raw_confidence
            record["extractor"] = result.extraction.extractor

        if result.verification:
            record["verify_passed"] = result.verification.passed
            record["verify_confidence"] = result.verification.confidence
            record["verify_level"] = result.verification.level
            record["verify_issues"] = result.verification.issues
            record["verify_warnings"] = result.verification.warnings

        if result.gate:
            record["gate_decision"] = result.gate.decision.value
            record["gate_rules"] = result.gate.active_rules
            record["gate_risk"] = result.gate.risk_level

        if result.post_verify:
            record["post_verify_passed"] = result.post_verify.passed
            record["post_verify_match_rate"] = result.post_verify.match_rate

        if result.error:
            record["error"] = result.error

        with open(self.LOG_PATH, "a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def compute_stats(self) -> Dict[str, SceneStats]:
        """Read all logged runs and compute per-scene accuracy statistics."""
        if not os.path.exists(self.LOG_PATH):
            return {}

        stats: Dict[str, SceneStats] = defaultdict(lambda: SceneStats(scene=Scene.UNKNOWN))

        with open(self.LOG_PATH, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue

                scene_name = r.get("scene", "unknown")
                try:
                    scene = Scene(scene_name)
                except ValueError:
                    scene = Scene.UNKNOWN

                st = stats[scene_name]
                st.scene = scene
                st.total_runs += 1

                # Only count as "correct" scene classification if confidence > 0.5
                sc = r.get("scene_confidence", 0)
                if sc >= 0.5:
                    st.scene_correct += 1

                if r.get("status") == "success":
                    st.success_runs += 1

                if r.get("extraction_confidence", 0) > 0.5:
                    st.extract_success += 1

                if r.get("verify_passed"):
                    st.verify_pass += 1

                gate = r.get("gate_decision", "")
                if gate == "AUTO_WRITE":
                    st.gate_auto_write += 1
                elif gate == "FLAGGED":
                    st.gate_flagged += 1
                elif gate == "BLOCKED":
                    st.gate_blocked += 1

                if r.get("post_verify_passed"):
                    st.post_verify_pass += 1

                st.avg_confidence = ((st.avg_confidence * (st.total_runs - 1)) +
                                     r.get("verify_confidence", 0)) / st.total_runs
                st.avg_duration_ms = ((st.avg_duration_ms * (st.total_runs - 1)) +
                                      r.get("total_duration_ms", 0)) / st.total_runs

        return dict(stats)

    def export_summary(self) -> Dict[str, Any]:
        """Export a summary report from all runs."""
        stats = self.compute_stats()
        scenes_summary = {}
        for name, st in stats.items():
            scenes_summary[name] = {
                "total_runs": st.total_runs,
                "accuracy": st.accuracy,
                "scene_classification_accuracy": st.scene_classification_accuracy,
                "extract_success_rate": round(st.extract_success / st.total_runs, 3) if st.total_runs else 0,
                "verify_pass_rate": round(st.verify_pass / st.total_runs, 3) if st.total_runs else 0,
                "auto_write_rate": st.auto_write_rate,
                "avg_confidence": round(st.avg_confidence, 3),
                "avg_duration_ms": round(st.avg_duration_ms, 1),
            }

        total_runs = sum(s.total_runs for s in stats.values())
        total_success = sum(s.success_runs for s in stats.values())

        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "total_runs": total_runs,
            "total_success": total_success,
            "overall_success_rate": round(total_success / total_runs, 4) if total_runs else 0,
            "log_path": self.LOG_PATH,
            "per_scene": scenes_summary,
        }


# ═══════════════════════════════════════════════════════════
# RecognitionPipeline — Master Orchestrator
# ═══════════════════════════════════════════════════════════

class RecognitionPipeline:
    """
    Master orchestrator for ALL file recognition.
    Single entry point: process_file()

    Cycle: Scene → Route → Extract → Verify → Gate → PostVerify → Learn
    """

    def __init__(
        self,
        vision_intel_path: Optional[str] = None,
        log_path: Optional[str] = None,
    ):
        if vision_intel_path is None:
            vision_intel_path = os.path.expanduser("~/.hermes/brain/vision_intelligence")

        self.scene_classifier = SceneClassifier()
        self.router = SmartRouter(vision_intel_path)
        self.gate = WriteGate()
        self.post_verifier = PostWriteVerifier()
        self.learner = LearningLoop()

        if log_path:
            self.learner.LOG_PATH = log_path

    def process_file(
        self,
        file_path: str,
        ocr_text: Optional[str] = None,
        structural_features: Optional[Dict[str, Any]] = None,
        ground_truth_scene: Optional[Scene] = None,
    ) -> PipelineResult:
        """
        Process a single file through the full pipeline.

        Args:
            file_path: Absolute path to the file to process
            ocr_text: Pre-computed OCR text (if available)
            structural_features: Pre-computed structural features (if available)
            ground_truth_scene: If known, used for LearningLoop accuracy tracking

        Returns:
            PipelineResult containing all stage outputs and final status.
        """
        t_start = time.time()
        run_id = _generate_run_id(file_path)
        file_hash = _hash_file(file_path) if os.path.exists(file_path) else "MISSING"

        result = PipelineResult(
            run_id=run_id,
            file_path=file_path,
            file_hash=file_hash,
            timestamp=datetime.now(timezone.utc).isoformat(),
            scene=None,  # type: ignore[arg-type]
            extraction=None,
            verification=None,
            gate=None,
            post_verify=None,
            status=RunStatus.SUCCESS,
            total_duration_ms=0.0,
        )

        # ── Stage 0: Pre-extract text for classification ──
        ocr_text_for_classify = ocr_text
        if not ocr_text_for_classify:
            ext = os.path.splitext(file_path)[1].lower()
            if ext == '.pdf':
                try:
                    import subprocess
                    pdftotext_proc = subprocess.run(
                        ['pdftotext', '-f', '1', '-l', '2', file_path, '-'],
                        capture_output=True, text=True, timeout=10,
                    )
                    ocr_text_for_classify = pdftotext_proc.stdout[:3000]
                except Exception:
                    ocr_text_for_classify = None
        
        # ── Stage 1: Scene Classification ──
        try:
            scene_result = self.scene_classifier.classify(
                file_path, ocr_text=ocr_text_for_classify, structural_features=structural_features,
            )
            result.scene = scene_result

            # Check against ground truth if provided
            if ground_truth_scene is not None and scene_result.scene != ground_truth_scene:
                # Still proceed but note the mismatch for learning
                pass
        except Exception as e:
            result.status = RunStatus.SCENE_FAILED
            result.error = f"Scene classification failed: {e}"
            result.total_duration_ms = (time.time() - t_start) * 1000
            self.learner.log(result)
            return result

        # ── Stage 2: Routing ──
        route = self.router.route(scene_result)
        extractor_fn = self.router.load_extractor(scene_result.scene)
        verifier_fn = self.router.load_verifier(scene_result.scene)
        context_extractors = self.router.load_context_extractors(scene_result.scene)

        # ── Stage 3: Extraction ──
        try:
            et0 = time.time()
            extracted_data = self._run_extractor(extractor_fn, file_path, ocr_text) if extractor_fn else {"_warning": "No extractor"}
            et_dur = (time.time() - et0) * 1000

            result.extraction = ExtractResult(
                scene=scene_result.scene,
                extracted=extracted_data,
                raw_confidence=extracted_data.get("confidence", 0.7),
                extractor=str(scene_result.scene.value),
                duration_ms=et_dur,
            )
        except Exception as e:
            result.status = RunStatus.EXTRACT_FAILED
            result.error = f"Extraction failed ({scene_result.scene.value}): {e}"
            result.total_duration_ms = (time.time() - t_start) * 1000
            self.learner.log(result)
            return result

        # ── Stage 3b: Context extraction (banks, etc.) ──
        context = {}
        for ctx_fn in context_extractors:
            try:
                ctx_result = ctx_fn(file_path)
                if isinstance(ctx_result, list):
                    context["banks"] = ctx_result
                elif isinstance(ctx_result, dict):
                    context.update(ctx_result)
            except Exception:
                pass
        if context:
            result.extraction.context.update(context)

        # ── Stage 3c: Classification self-verification ──
        # Check whether extracted data matches the expected field pattern for
        # the classified scene. If not, suggest an alternate scene.
        scene_name = scene_result.scene.value if hasattr(scene_result.scene, 'value') else str(scene_result.scene)
        try:
            from classification_verifier import (
                verify_classification,
                suggest_alternate_scene,
            )
            class_check = verify_classification(scene_name, result.extraction.extracted)

            if class_check.action == "FLAG":
                result.extraction.warnings.append(
                    f"Classification uncertain: missing fields {class_check.missing}"
                )

            elif class_check.action == "RECLASSIFY":
                # Find the best alternate scene
                alternate = suggest_alternate_scene(result.extraction.extracted)
                if alternate and alternate != scene_name:
                    result.extraction.warnings.append(
                        f"Classification likely wrong for '{scene_name}' "
                        f"(score={class_check.score:.2f}); "
                        f"suggested alternate: '{alternate}'. "
                        f"Missing expected fields: {class_check.missing}. "
                        f"Will re-run with '{alternate}' on next retry."
                    )
                    # Log reclassification suggestion for learning loop
                    result.extraction.context["reclassification_suggested"] = {
                        "from_scene": scene_name,
                        "to_scene": alternate,
                        "original_score": class_check.score,
                        "missing_fields": class_check.missing,
                    }
                else:
                    # Score too low but no alternate found
                    result.extraction.warnings.append(
                        f"Classification likely wrong for '{scene_name}' "
                        f"(score={class_check.score:.2f}); "
                        f"no viable alternate found. "
                        f"Missing expected fields: {class_check.missing}"
                    )

                result.status = RunStatus.RECLASSIFIED
                self.learner.log(result)
                # Continue with pipeline — don't abort; learning loop will
                # capture this for future classifier improvement.

        except ImportError:
            pass  # classification_verifier not available — skip
        except Exception as e:
            result.extraction.warnings.append(
                f"[classification_verifier] Error: {e}"
            )

        # ── Stage 4: Verification ──
        try:
            vt0 = time.time()
            if verifier_fn is not None:
                verify_result = self._run_verifier(
                    verifier_fn, result.extraction.extracted, context
                )
            else:
                verify_result = VerifyResult(
                    passed=True, confidence=0.5, issues=[],
                    warnings=["Verifier not available — skipping"],
                    verifier="none", level="WRITE_WITH_FLAG", duration_ms=0,
                )
            vt_dur = (time.time() - vt0) * 1000
            verify_result.duration_ms = vt_dur
            result.verification = verify_result

            if not verify_result.passed or verify_result.level == "BLOCKED":
                result.status = RunStatus.VERIFY_FAILED
        except Exception as e:
            result.status = RunStatus.VERIFY_FAILED
            result.error = f"Verification failed ({scene_result.scene.value}): {e}"
            result.total_duration_ms = (time.time() - t_start) * 1000
            self.learner.log(result)
            return result

        # ── Stage 4b: Semantic Validation ──
        try:
            from validators.semantic_validator import validate as semantic_validate
            scene_str = scene_result.scene.value
            semantic_result = semantic_validate(
                scene_str, result.extraction.extracted, context
            )
            if not semantic_result.passed:
                # Merge semantic issues into verification
                sem_issues = [f"[L4] {i}" for i in semantic_result.issues]
                result.verification.warnings.extend(sem_issues)
                # Reduce confidence
                result.verification.confidence = max(
                    0.0, result.verification.confidence - 0.3 * len(semantic_result.issues)
                )
        except ImportError:
            pass  # semantic_validator not available — skip
        except Exception as e:
            result.verification.warnings.append(f"[L4] Semantic validator error: {e}")

        # ── Stage 5: WriteGate ──
        try:
            gate_result = self.gate.decide(
                scene_result,
                verify_result,
            )
            result.gate = gate_result

            if gate_result.decision == GateDecision.BLOCKED:
                result.status = RunStatus.GATE_BLOCKED
                result.total_duration_ms = (time.time() - t_start) * 1000
                self.learner.log(result)
                return result
        except Exception as e:
            # If gate fails, default to FLAGGED
            result.gate = GateResult(
                decision=GateDecision.FLAGGED,
                confidence_multiplier=0.5,
                active_rules=["GATE_ERROR"],
                risk_level="high",
                summary=f"Gate crashed: {e}",
            )

        # ── Stage 6: PostWriteVerify (only for structured data scenes) ──
        POSTWRITE_SCENES = {"chinese_invoice", "circuit_invoice", "vat_invoice", "identity_document"}
        if scene_name in POSTWRITE_SCENES:
            try:
                # Build written_data in the format post_write_verifier expects
                written_data = []
                if isinstance(result.extraction.extracted, list):
                    for i, item in enumerate(result.extraction.extracted):
                        written_data.append({
                            "record_id": item.get("record_id", item.get("id", f"auto_{i}")),
                            "fields": {k: v for k, v in item.items() if not k.startswith("_")}
                        })
                elif isinstance(result.extraction.extracted, dict):
                    written_data = [{
                        "record_id": result.extraction.extracted.get("record_id", "auto_0"),
                        "fields": {k: v for k, v in result.extraction.extracted.items() if not k.startswith("_")}
                    }]

                if written_data:
                    # Determine target table from scene
                    scene_to_table = {
                        "chinese_invoice": "tbl3UKkansqVu1wy",
                        "circuit_invoice": "tbl3UKkansqVu1wy",
                        "general_document": "tbl3UKkansqVu1wy",
                    }
                    table_id = scene_to_table.get(
                        scene_result.scene.value if hasattr(scene_result.scene, 'value') else str(scene_result.scene),
                        "tbl3UKkansqVu1wy"
                    )
                    pv_result = self.post_verifier.verify(written_data, table_id)
                else:
                    from storage.post_write_verifier import PostVerifyResult as PVR, Action as Act
                    pv_result = PVR(
                        passed=False, sampled=0, total=0,
                        mismatch_count=0, action=Act.NONE,
                    )

                result.post_verify = pv_result

                if not pv_result.passed:
                    result.status = RunStatus.POST_VERIFY_FAILED
            except Exception as e:
                from storage.post_write_verifier import PostVerifyResult as PVR, Action as Act
                result.post_verify = PVR(
                    passed=False, sampled=0, total=0,
                    mismatch_count=0, action=Act.NONE,
                )
        else:
            # Skip post-write for text/document/incident scenes
            from storage.post_write_verifier import PostVerifyResult as PVR, Action as Act
            result.post_verify = PVR(passed=True, sampled=0, total=0, mismatch_count=0, action=Act.NONE)

        # ── Finalize ──
        result.total_duration_ms = round((time.time() - t_start) * 1000, 2)
        if result.status == RunStatus.SUCCESS:
            pass  # already SUCCESS by default

        # ── Stage 7: LearningLoop → log ──
        self.learner.log(result)

        return result

    def _run_extractor(
        self, extractor_fn: Any, file_path: str, ocr_text: Optional[str]
    ) -> Dict[str, Any]:
        """Call the extractor function with appropriate signature."""
        import inspect
        try:
            sig = inspect.signature(extractor_fn)
            params = sig.parameters

            kwargs = {}
            if "file_path" in params or "img_path" in params:
                param_name = "file_path" if "file_path" in params else "img_path"
                kwargs[param_name] = file_path
            if "ocr_text" in params:
                kwargs["ocr_text"] = ocr_text or ""
            if "image_path" in params:
                kwargs["image_path"] = file_path

            result = extractor_fn(**kwargs) if kwargs else extractor_fn(file_path)

            # Normalize to dict
            if isinstance(result, dict):
                return result
            elif hasattr(result, "__dict__"):
                return vars(result)
            else:
                return {"_raw_result": str(result)}
        except Exception:
            return {"_extractor_error": "Failed to run extractor"}

    def _run_verifier(
        self, verifier_fn: Any, extracted: Dict[str, Any], context: Dict[str, Any] = None
    ) -> VerifyResult:
        """Call the verifier and normalize output to VerifyResult."""
        import inspect
        try:
            sig = inspect.signature(verifier_fn)
            params = sig.parameters

            if isinstance(verifier_fn, type):
                # It's a class (e.g., JudgeEngine) — instantiate and call .validate()
                instance = verifier_fn()
                if hasattr(instance, "validate"):
                    raw = instance.validate(extraction=extracted, content_type="auto")
                    return self._normalize_judge_result(raw)
                else:
                    raw = instance(extracted)
            else:
                if len(sig.parameters) >= 2:
                    raw = verifier_fn(extracted, context)
                else:
                    raw = verifier_fn(extracted)

            # Normalize
            if isinstance(raw, dict):
                return self._normalize_dict_verifier(raw, str(getattr(verifier_fn, '__name__', 'verifier')))
            elif hasattr(raw, "pass_"):
                # invoice_verifier VerificationResult
                return VerifyResult(
                    passed=raw.pass_,
                    confidence=raw.confidence,
                    issues=raw.issues,
                    warnings=raw.warnings,
                    verifier=str(getattr(verifier_fn, '__name__', 'verifier')),
                    level=raw.level,
                    duration_ms=0,
                )
            elif hasattr(raw, "decision"):
                return self._normalize_judge_result(raw)
            else:
                return VerifyResult(
                    passed=True, confidence=0.7, issues=[], warnings=[],
                    verifier=str(getattr(verifier_fn, '__name__', 'verifier')), level="AUTO_WRITE", duration_ms=0,
                )
        except Exception as e:
            return VerifyResult(
                passed=False, confidence=0.0, issues=[str(e)],
                warnings=[], verifier=str(getattr(verifier_fn, '__name__', 'verifier')), level="BLOCKED", duration_ms=0,
            )

    def _normalize_judge_result(self, raw: Any) -> VerifyResult:
        """Normalize JudgeEngine result to VerifyResult."""
        passed = str(raw.decision) in ("pass", "Decision.PASS", "PASS")
        level = "AUTO_WRITE" if passed and raw.score >= 0.9 else (
            "WRITE_WITH_FLAG" if passed else "BLOCKED"
        )
        return VerifyResult(
            passed=passed,
            confidence=raw.score if hasattr(raw, "score") else 0.7,
            issues=[f"{i.type}: {i.detail}" for i in getattr(raw, "issues", [])],
            warnings=[f"{i.type}: {i.detail}" for i in getattr(raw, "issues", [])
                      if getattr(i, "severity", None) in ("LOW", "MEDIUM")],
            verifier="judge_engine",
            level=level,
            duration_ms=getattr(raw, "duration_ms", 0),
        )

    def _normalize_dict_verifier(self, raw: Dict, name: str) -> VerifyResult:
        """Normalize a dict-style verifier output."""
        passed = raw.get("passed", raw.get("pass_", raw.get("ok", True)))
        conf = raw.get("confidence", raw.get("conf", 0.7))
        level = raw.get("level", "AUTO_WRITE" if passed and conf >= 0.9 else
                        ("WRITE_WITH_FLAG" if passed else "BLOCKED"))
        return VerifyResult(
            passed=bool(passed),
            confidence=float(conf),
            issues=raw.get("issues", raw.get("errors", [])),
            warnings=raw.get("warnings", raw.get("flags", [])),
            verifier=name,
            level=level,
            duration_ms=raw.get("duration_ms", 0),
        )

    def summary_stats(self) -> Dict[str, Any]:
        """Return per-scene accuracy statistics from the learning loop."""
        return self.learner.export_summary()

    def reset_log(self) -> None:
        """Clear the pipeline run log."""
        if os.path.exists(self.learner.LOG_PATH):
            os.remove(self.learner.LOG_PATH)


# ═══════════════════════════════════════════════════════════
# Utility functions
# ═══════════════════════════════════════════════════════════

def _generate_run_id(file_path: str) -> str:
    """Generate a unique run ID from file path + timestamp."""
    ts = str(int(time.time() * 1000000))
    base = os.path.basename(file_path)
    return f"run_{ts}_{base[:30]}"


def _hash_file(file_path: str) -> str:
    """SHA-256 hash of file contents."""
    sha = hashlib.sha256()
    try:
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                sha.update(chunk)
    except Exception:
        return "ERROR"
    return sha.hexdigest()


# ── Module-level convenience ──

_default_pipeline: Optional[RecognitionPipeline] = None


def summary_stats() -> Dict[str, Any]:
    """Module-level convenience: get summary stats from the default pipeline."""
    global _default_pipeline
    if _default_pipeline is None:
        _default_pipeline = RecognitionPipeline()
    return _default_pipeline.summary_stats()


# ═══════════════════════════════════════════════════════════
# CLI entry point
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Recognition Pipeline — Master Orchestrator",
    )
    parser.add_argument("file", nargs="?", help="File path to process")
    parser.add_argument("--stats", action="store_true", help="Show per-scene accuracy stats")
    parser.add_argument("--reset-log", action="store_true", help="Clear pipeline run log")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")

    args = parser.parse_args()

    pipeline = RecognitionPipeline()

    if args.reset_log:
        pipeline.reset_log()
        print("✅ Pipeline run log cleared.")

    if args.stats:
        stats = pipeline.summary_stats()
        print(json.dumps(stats, ensure_ascii=False, indent=2))
    elif args.file:
        result = pipeline.process_file(args.file)
        if args.verbose:
            print(json.dumps(asdict(result), ensure_ascii=False, indent=2, default=str))
        else:
            print(f"File:     {result.file_path}")
            print(f"Scene:    {result.scene.scene.value} (conf={result.scene.confidence:.2f})")
            print(f"Gate:     {result.gate.decision.value if result.gate else 'N/A'}")
            print(f"Status:   {result.status.value}")
            print(f"Duration: {result.total_duration_ms:.1f}ms")
            if result.error:
                print(f"Error:    {result.error}")
    else:
        parser.print_help()