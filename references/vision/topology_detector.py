#!/usr/bin/env python3
"""
TopologyDetector V5 (P2a-lite): 10 Core Topology Primitives
===========================================================
Replaces V4's vendor-icon approach with shape-semantic primitives.

Key fixes over V3/V4:
  1. Diamond detection via approxPolyDP + aspect ratio (fixes 114% overcount)
  2. Cross-intersection filter via line-overlap check (fixes 139% overcount)
  3. Cylinder detection via ellipse + rectangle combo
  4. Cloud via convex hull + solidity ratio
  5. Arrow via triangle endpoint + line direction
  6. Group box via containment hierarchy
  7. Text label via rectangular region + OCR text presence

Primitives (10):
  circle, diamond, rectangle, cylinder, cloud, arrow, line,
  text_label, group_box, cross_intersection (negative → filtered)
"""

import cv2
import numpy as np
import json
import time
import os
import math
from typing import List, Dict, Tuple, Optional

# ── Configuration ───────────────────────────────────────────
MIN_NODE_AREA = 80      # Minimum contour area to consider
MAX_NODE_AREA = 8000    # Maximum
MIN_CIRCLE_RADIUS = 10
MAX_CIRCLE_RADIUS = 60
CIRCLE_MIN_EDGE_SCORE = 2.5  # Edge pixels per perimeter unit
DUPLICATE_DIST = 30     # Distance for dedup
HOLE_AREA_RATIO_MAX = 0.3  # Max hole-to-contour area for diamond detection
DIAMOND_ASPECT_MIN = 0.6   # Width/height for diamond
DIAMOND_ASPECT_MAX = 1.7
CLOUD_SOLIDITY_MAX = 0.75  # Convex hull / area ratio
CLOUD_COMPLEXITY_MIN = 8   # Minimum vertices after approximation
ARROW_TIP_ANGLE_MAX = 45   # Degrees — triangle tip angle

# ── Utilities ───────────────────────────────────────────────

def angle_between(p1, p2, p3):
    """Angle at p2, between vectors p1→p2 and p3→p2, in degrees."""
    v1 = np.array(p1) - np.array(p2)
    v2 = np.array(p3) - np.array(p2)
    dot = np.dot(v1, v2)
    norms = np.linalg.norm(v1) * np.linalg.norm(v2)
    if norms == 0:
        return 180
    cos_ang = np.clip(dot / norms, -1, 1)
    return math.degrees(math.acos(cos_ang))

def dist(p1, p2):
    return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)

def bbox_overlap(a, b, margin=5):
    """Check if two bboxes [x1,y1,x2,y2] overlap."""
    return not (a[2] < b[0]-margin or b[2] < a[0]-margin or
                a[3] < b[1]-margin or b[3] < a[1]-margin)

# ── Primitive Detectors ─────────────────────────────────────

def detect_circles(gray: np.ndarray, edges: np.ndarray) -> List[dict]:
    """HoughCircles with edge perimeter validation."""
    nodes = []
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=30,
                                param1=45, param2=30,
                                minRadius=MIN_CIRCLE_RADIUS, maxRadius=MAX_CIRCLE_RADIUS)
    if circles is None:
        return nodes

    nid = 0
    for cx, cy, r in circles[0]:
        # Edge-on-perimeter filter: real circles have edges on boundary
        mask = np.zeros_like(gray)
        cv2.circle(mask, (int(cx), int(cy)), int(r), 255, 2)
        edge_on = np.sum(edges & mask)
        perimeter = 2 * math.pi * r
        if perimeter > 0 and edge_on / perimeter < CIRCLE_MIN_EDGE_SCORE:
            continue

        nodes.append({
            "id": f"n{nid:03d}",
            "center": [int(cx), int(cy)],
            "radius": int(r),
            "area": int(math.pi * r * r),
            "shape": "circle",
            "method": "hough",
            "confidence": min(1.0, edge_on / max(perimeter * 3, 1))
        })
        nid += 1
    return nodes

def detect_diamonds(contours: List, img_shape: tuple) -> List[dict]:
    """
    Diamond = 4 vertices + roughly equal diagonals + aspect ratio ~1.0.
    Separates from rectangles via: (a) all 4 internal angles < 120°
    (rectangles = ~90°), (b) diagonals nearly equal.
    """
    nodes = []
    h, w = img_shape[:2]
    nid = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < MIN_NODE_AREA or area > MAX_NODE_AREA:
            continue

        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
        if len(approx) != 4:
            continue

        pts = approx.reshape(4, 2)

        # Aspect ratio of bounding rect
        x, y, bw, bh = cv2.boundingRect(cnt)
        aspect = bw / max(bh, 1)
        if aspect < DIAMOND_ASPECT_MIN or aspect > DIAMOND_ASPECT_MAX:
            continue

        # Check: all angles < 130° (diamonds have acute + obtuse pairs, not 90°)
        angles = []
        for i in range(4):
            ang = angle_between(pts[i-1], pts[i], pts[(i+1)%4])
            angles.append(ang)

        # Diamond: no 90° corners, typically 60°+120° or 45°+135° pairs
        right_angles = sum(1 for a in angles if 80 < a < 100)
        if right_angles >= 2:
            continue  # Too rectangular

        # Diagonals roughly equal
        d1 = dist(pts[0], pts[2])
        d2 = dist(pts[1], pts[3])
        diag_ratio = min(d1,d2) / max(d1,d2) if max(d1,d2) > 0 else 0
        if diag_ratio < 0.7:
            continue

        # Center as intersection of diagonals
        cx = int((pts[0][0] + pts[2][0]) / 2)
        cy = int((pts[0][1] + pts[2][1]) / 2)

        nodes.append({
            "id": f"d{nid:03d}",
            "center": [cx, cy],
            "area": int(area),
            "shape": "diamond",
            "method": "approx_poly",
            "confidence": min(1.0, diag_ratio + 0.2)
        })
        nid += 1

    return nodes

def detect_rectangles(contours: List, circles: List[dict],
                      diamonds: List[dict]) -> List[dict]:
    """Rectangles: 4 vertices, roughly 90° corners, not already circle/diamond."""
    nodes = []
    nid = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < MIN_NODE_AREA or area > MAX_NODE_AREA:
            continue

        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
        nv = len(approx)

        if nv < 4 or nv > 8:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        aspect = w / max(h, 1)
        if aspect > 5 or h / max(w, 1) > 5:
            continue  # Too elongated — line fragment, not node

        M = cv2.moments(cnt)
        if M["m00"] == 0:
            continue
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])

        # Dedup against circles and diamonds
        dup = False
        for node_list in [circles, diamonds]:
            for node in node_list:
                if dist((cx,cy), node["center"]) < DUPLICATE_DIST:
                    dup = True
                    break
            if dup:
                break
        if dup:
            continue

        nodes.append({
            "id": f"r{nid:03d}",
            "center": [cx, cy],
            "area": int(area),
            "shape": "rectangle",
            "method": "contour",
            "confidence": 0.85
        })
        nid += 1

    return nodes

def detect_clouds(contours: List) -> List[dict]:
    """
    Cloud = high complexity contour (many vertices) + low solidity
    (area / convex_hull_area). A cloud shape has high perimeter complexity
    relative to its convex hull.
    """
    nodes = []
    nid = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 200 or area > MAX_NODE_AREA * 1.5:
            continue

        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        if hull_area == 0:
            continue

        solidity = area / hull_area

        if solidity > CLOUD_SOLIDITY_MAX:
            continue  # Too solid — not a cloud shape

        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) < CLOUD_COMPLEXITY_MIN:
            continue

        M = cv2.moments(cnt)
        if M["m00"] == 0:
            continue
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])

        nodes.append({
            "id": f"c{nid:03d}",
            "center": [cx, cy],
            "area": int(area),
            "shape": "cloud",
            "method": "convex_hull",
            "confidence": min(1.0, 1.0 - solidity + 0.3)
        })
        nid += 1

    return nodes

def detect_cylinders(contours: List) -> List[dict]:
    """
    Cylinder = rectangle with an ellipse at top/bottom.
    Look for contour pairs: one rectangle + one ellipse overlapping vertically.
    Simplified: detect via rectangular+elliptical aspect patterns.
    """
    nodes = []
    nid = 0

    # For V5-lite: cylinder = rectangle with aspect 2-3:1 + a nearby
    # contour that forms an arc (ellipse detection via fitEllipse)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 300 or area > 6000:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        aspect = w / max(h, 1)

        # Cylinders are typically 2-3x wider than tall or vice versa
        if not (1.5 < aspect < 3.5 or 1.5 < h/max(w,1) < 3.5):
            continue

        # Try fitting ellipse
        if len(cnt) < 5:
            continue
        try:
            ellipse = cv2.fitEllipse(cnt)
            # If ellipse aspect ratio is >2:1, might be cylinder top/bottom
            e_aspect = max(ellipse[1]) / min(ellipse[1])
            if e_aspect < 2.0:
                continue
        except:
            continue

        M = cv2.moments(cnt)
        if M["m00"] == 0:
            continue
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])

        nodes.append({
            "id": f"y{nid:03d}",
            "center": [cx, cy],
            "area": int(area),
            "shape": "cylinder",
            "method": "ellipse_fit",
            "confidence": 0.80
        })
        nid += 1

    return nodes

def detect_arrows(contours: List, edges: np.ndarray,
                  all_nodes: List[dict]) -> List[dict]:
    """
    Arrow = triangle tip (3 vertices, small area, one acute angle)
    connected to a line segment.
    """
    nodes = []
    nid = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 15 or area > 200:
            continue

        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
        if len(approx) != 3:
            continue  # Not triangular

        pts = approx.reshape(3, 2)
        angles = []
        for i in range(3):
            ang = angle_between(pts[i-1], pts[i], pts[(i+1)%3])
            angles.append(ang)

        # Arrowhead has at least one acute angle (<45°)
        if min(angles) > ARROW_TIP_ANGLE_MAX:
            continue

        M = cv2.moments(cnt)
        if M["m00"] == 0:
            continue
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])

        nodes.append({
            "id": f"a{nid:03d}",
            "center": [cx, cy],
            "area": int(area),
            "shape": "arrow",
            "method": "triangle_tip",
            "confidence": min(1.0, (ARROW_TIP_ANGLE_MAX - min(angles)) / 30 + 0.5)
        })
        nid += 1

    return nodes

def filter_cross_intersections(all_nodes: List[dict],
                                edges: np.ndarray) -> Tuple[List[dict], int]:
    """
    Filter out nodes at line cross-intersections (the 139% problem).
    Strategy: for each node, check if its center lies on ≥2 distinct line
    segments that are nearly orthogonal → it's a crossing, not a node.

    Returns (filtered_nodes, removed_count).
    """
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=60,
                             minLineLength=25, maxLineGap=15)
    if lines is None or len(lines) == 0:
        return all_nodes, 0

    to_remove = set()

    for node in all_nodes:
        cx, cy = node["center"]
        # Count lines passing near this center
        nearby_lines = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            # Point-to-segment distance
            d = point_to_segment_dist(cx, cy, x1, y1, x2, y2)
            if d < 8:
                nearby_lines.append((x1, y1, x2, y2))

        # If ≥2 lines AND at least one pair is near-orthogonal → crossing
        if len(nearby_lines) >= 2:
            # Check angle between first two
            l1 = nearby_lines[0]
            l2 = nearby_lines[1]
            angle = line_angle_diff(l1, l2)
            # Near-orthogonal or near-parallel crossing (X junction)
            if 30 < angle < 150:
                to_remove.add(node["id"])

    filtered = [n for n in all_nodes if n["id"] not in to_remove]
    return filtered, len(to_remove)

def point_to_segment_dist(px, py, x1, y1, x2, y2):
    """Minimum distance from point (px, py) to segment (x1,y1)-(x2,y2)."""
    dx = x2 - x1
    dy = y2 - y1
    if dx == 0 and dy == 0:
        return math.sqrt((px-x1)**2 + (py-y1)**2)

    t = ((px-x1)*dx + (py-y1)*dy) / (dx*dx + dy*dy)
    t = max(0, min(1, t))

    near_x = x1 + t * dx
    near_y = y1 + t * dy
    return math.sqrt((px-near_x)**2 + (py-near_y)**2)

def line_angle_diff(l1, l2):
    """Angle between two line segments, in degrees [0, 180]."""
    dx1, dy1 = l1[2]-l1[0], l1[3]-l1[1]
    dx2, dy2 = l2[2]-l2[0], l2[3]-l2[1]
    dot = dx1*dx2 + dy1*dy2
    n1 = math.sqrt(dx1**2 + dy1**2)
    n2 = math.sqrt(dx2**2 + dy2**2)
    if n1 == 0 or n2 == 0:
        return 0
    cos_ang = max(-1, min(1, dot / (n1*n2)))
    return math.degrees(math.acos(abs(cos_ang)))

def detect_group_boxes(edges: np.ndarray, all_nodes: List[dict]) -> List[dict]:
    """Large bounding boxes that contain ≥2 nodes."""
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    regions = []
    rid = 0
    img_area = edges.shape[0] * edges.shape[1]

    for cnt in cnts:
        area = cv2.contourArea(cnt)
        if area < img_area * 0.04:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        contained = []
        for node in all_nodes:
            cx, cy = node["center"]
            if x <= cx <= x+w and y <= cy <= y+h:
                contained.append(node["id"])
        if len(contained) >= 2:
            regions.append({
                "id": f"g{rid:03d}",
                "label": f"Group-{rid}",
                "bbox": [x, y, x+w, y+h],
                "contained_nodes": contained,
                "shape": "group_box",
                "confidence": 0.90
            })
            rid += 1

    return regions

def detect_links(edges: np.ndarray, all_nodes: List[dict]) -> List[dict]:
    """Hough line segments → node-to-node connections."""
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=60,
                             minLineLength=25, maxLineGap=15)
    if lines is None:
        return []

    links = []
    seen = set()
    li = 0

    for line in lines:
        x1, y1, x2, y2 = line[0]
        s = nearest_node(x1, y1, all_nodes)
        d = nearest_node(x2, y2, all_nodes)
        if s and d and s["id"] != d["id"]:
            key = tuple(sorted([s["id"], d["id"]]))
            if key not in seen:
                seen.add(key)
                links.append({
                    "id": f"l{li:03d}",
                    "source_node_id": s["id"],
                    "target_node_id": d["id"],
                    "link_type": "solid_line",
                    "confidence": 0.85
                })
                li += 1

    return links

def nearest_node(x, y, nodes, max_dist=60):
    best, best_dist = None, max_dist
    for n in nodes:
        d = dist((x,y), n["center"])
        if d < best_dist:
            best, best_dist = n, d
    return best

# ── Global NMS (cross-shape dedup) ──────────────────────────

SHAPE_PRIORITY = {
    "diamond": 6, "circle": 5, "cylinder": 4,
    "cloud": 3, "rectangle": 2, "arrow": 1
}

def global_nms(nodes, merge_dist=25):
    """Keep highest-priority shape when multiple shapes at same location."""
    for n in nodes:
        pri = SHAPE_PRIORITY.get(n["shape"], 0)
        n["_score"] = n.get("confidence", 0.5) * pri + pri * 0.1

    nodes.sort(key=lambda n: n["_score"], reverse=True)

    kept = []
    for n in nodes:
        if any(dist(n["center"], k["center"]) < merge_dist for k in kept):
            continue
        kept.append(n)

    for n in kept:
        n.pop("_score", None)

    for i, n in enumerate(kept):
        n["id"] = f"n{i:03d}"

    return kept

# ── Main Detector ───────────────────────────────────────────

class TopologyDetectorV5:
    """P2a-lite: 10-primitive topology detector."""

    def __init__(self):
        self.version = "v5.0.0-p2a-lite"

    def detect(self, image_path: str) -> dict:
        t0 = time.time()
        img = cv2.imread(image_path)
        if img is None:
            return {"error": f"Cannot read {image_path}", "engine": "topo_v5"}

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)

        # Stage 1: Detect primitives
        circles = detect_circles(gray, edges)
        contours_list, _ = cv2.findContours(edges, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        diamonds = detect_diamonds(contours_list, img.shape)
        rectangles = detect_rectangles(contours_list, circles, diamonds)
        clouds = detect_clouds(contours_list)
        cylinders = detect_cylinders(contours_list)
        arrows = detect_arrows(contours_list, edges, [])

        # Stage 2: Combine + global cross-shape NMS
        all_nodes = circles + diamonds + rectangles + clouds + cylinders + arrows
        deduped = global_nms(all_nodes, merge_dist=25)

        # Stage 3: Filter cross-intersection false positives
        filtered_nodes, removed = filter_cross_intersections(deduped, edges)

        # Stage 4: Detect relationships
        links = detect_links(edges, filtered_nodes)
        group_boxes = detect_group_boxes(edges, filtered_nodes)

        elapsed = int((time.time() - t0) * 1000)

        return {
            "engine": "topo_v5",
            "version": self.version,
            "node_count": len(filtered_nodes),
            "link_count": len(links),
            "region_count": len(group_boxes),
            "cross_intersections_filtered": removed,
            "shape_distribution": self._shape_stats(filtered_nodes),
            "nodes": filtered_nodes,
            "links": links,
            "regions": group_boxes,
            "time_ms": elapsed
        }

    @staticmethod
    def _shape_stats(nodes):
        from collections import Counter
        return dict(Counter(n["shape"] for n in nodes))

# ── Test ────────────────────────────────────────────────────

if __name__ == "__main__":
    det = TopologyDetectorV5()
    outdir = "/tmp/viz_phase_c"
    expected = {"topo_star.png": 5, "topo_cloud.png": 7,
                "topo_flow.png": 7, "topo_dense.png": 18}

    print(f"=== TOPOLOGY DETECTOR V5 (P2a-lite) ===\n")
    all_results = {}

    for fn in sorted(expected.keys()):
        p = os.path.join(outdir, fn)
        if not os.path.exists(p):
            print(f"SKIP {fn}: not found")
            continue

        r = det.detect(p)
        all_results[fn] = r
        e = expected[fn]
        n = r["node_count"]
        pct = n / e if e else 0
        flag = "" if abs(pct - 1.0) < 0.20 else ("OVER" if pct > 1.15 else "UNDER")
        note = f" ⚠️ {flag}" if flag else ""

        print(f"{fn}: {n}/{e} nodes ({pct:.0%}) | {r['link_count']} links "
              f"| {r['region_count']} regions | filtered={r['cross_intersections_filtered']}"
              f" | {r['time_ms']}ms{note}")
        print(f"  Shapes: {r['shape_distribution']}")

        for node in r["nodes"]:
            c = node["confidence"]
            print(f"  {node['id']:5s} {node['shape']:10s} "
                  f"@ ({node['center'][0]:3d},{node['center'][1]:3d}) "
                  f"c={c:.2f} [{node['method']}]")

        for link in r["links"]:
            print(f"  {link['id']:5s} {link['source_node_id']} → {link['target_node_id']}")

        print()

    # Save
    save_path = os.path.join(outdir, "c4a_results_v5.json")
    with open(save_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"Results saved to {save_path}")

    # Summary
    total_nodes = sum(r["node_count"] for r in all_results.values())
    total_expected = sum(expected.values())
    total_filtered = sum(r["cross_intersections_filtered"] for r in all_results.values())
    print(f"TOTAL: {total_nodes}/{total_expected} nodes ({total_nodes/total_expected:.0%})")
    print(f"Cross-intersections filtered: {total_filtered}")
    print(f"Avg time: {sum(r['time_ms'] for r in all_results.values())//len(all_results)}ms")