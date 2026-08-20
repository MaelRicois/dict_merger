#!/usr/bin/env python3
"""
Inspection et calage vectoriel direct des PDF DICT (PyMuPDF).

Extrait les croisillons de carroyage (`page.get_drawings()`) et les libelles
de coordonnees projetees (`page.get_text("words")`), associe croix <-> labels,
puis calcule une affine pixel/PDF → CRS (Lambert-93 prioritaire) et l'emprise
WGS84 des coins utiles.

Usage :
  py scripts/vector_grid_calibrator.py
  py scripts/vector_grid_calibrator.py --pdf data/xxx.pdf
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz  # type: ignore

try:
    from pyproj import Transformer
except ImportError:  # pragma: no cover
    Transformer = None  # type: ignore

# ---------------------------------------------------------------------------
# Plages CRS (France metropolitaine)
# ---------------------------------------------------------------------------

# Lambert-93 : X ~ 100k..1.3M , Y ~ 6.0M..7.2M
L93_X = (100_000.0, 1_300_000.0)
L93_Y = (6_000_000.0, 7_200_000.0)
# Coniques conformes CC42..CC50
CC_X = (1_300_000.0, 1_900_000.0)
CC_Y = (3_500_000.0, 5_500_000.0)
# Pseudo-Mercator (souvent SDEEG / Enedis)
WEB_X = (-200_000.0, 1_200_000.0)
WEB_Y = (5_000_000.0, 6_800_000.0)

NUM_RE = re.compile(
    r"(?<![\d.])([+-]?\d{1,3}(?:[ \u00a0]\d{3})*(?:[.,]\d+)?|"
    r"[+-]?\d{4,8}(?:[.,]\d+)?)(?![\d])"
)


@dataclass
class Cross:
    x: float  # PDF user space (points)
    y: float
    arm_len: float
    page: int  # 1-based


@dataclass
class CoordLabel:
    value: float
    axis: str  # "X" | "Y" | "?" 
    crs_hint: str  # "L93" | "CC" | "WEB" | "WGS84" | "?"
    x: float
    y: float
    text: str
    page: int


@dataclass
class GcpPair:
    px: float
    py: float
    crs_x: float
    crs_y: float
    epsg: int
    source: str
    page: int


@dataclass
class PageCalib:
    page: int
    n_crosses: int = 0
    n_labels: int = 0
    labels_preview: list[str] = field(default_factory=list)
    n_gcps: int = 0
    ok: bool = False
    epsg: int | None = None
    method: str = ""
    meters_per_point: float | None = None
    rotation_deg: float | None = None
    rms_m: float | None = None
    rms_mm: float | None = None
    bounds_wgs84: dict | None = None
    corners_wgs84: dict | None = None
    affine_2x3: list[list[float]] | None = None
    gcps: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass
class PdfReport:
    pdf: str
    operator: str
    pages_scanned: int
    best: PageCalib | None
    pages: list[PageCalib] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers geometriques
# ---------------------------------------------------------------------------

def _parse_number(raw: str) -> float | None:
    t = raw.replace("\u00a0", " ").replace(" ", "").replace(",", ".")
    try:
        return float(t)
    except ValueError:
        return None


def _classify_metric(value: float) -> tuple[str, str]:
    """
    Retourne (axis_hint, crs_hint).
    axis_hint : X / Y / ?
    """
    v = abs(value)
    # Lambert-93
    if L93_X[0] <= v <= L93_X[1] and v < 2_000_000:
        # Ambiguite possible avec WEB X ; Y L93 est discriminant
        if L93_Y[0] <= v <= L93_Y[1]:
            return "Y", "L93"
        if 200_000 <= v <= 900_000:
            return "X", "L93"
    if L93_Y[0] <= v <= L93_Y[1]:
        return "Y", "L93"
    # CC42-50
    if CC_X[0] <= v <= CC_X[1]:
        return "X", "CC"
    if CC_Y[0] <= v <= CC_Y[1]:
        return "Y", "CC"
    # Web mercator metres
    if WEB_Y[0] <= v <= WEB_Y[1] and v > 4_500_000:
        return "Y", "WEB"
    if WEB_X[0] <= v <= WEB_X[1] and 100_000 < v < 1_000_000:
        return "X", "WEB"
    return "?", "?"


def _epsg_for_hint(hint: str, page_text: str = "") -> int:
    if hint == "L93":
        return 2154
    if hint == "CC":
        # Defaut CC45 (Gironde / Bordeaux) ; raffine via texte
        n = page_text.lower()
        for cc in range(42, 51):
            if f"cc{cc}" in n or f"epsg:39{cc}" in n or f"394{cc - 40}" in n:
                return 3900 + cc
        if "3945" in n:
            return 3945
        return 3945
    if hint == "WEB":
        return 3857
    if hint == "WGS84":
        return 4326
    return 2154


def _segment_orientation(
    x0: float, y0: float, x1: float, y1: float
) -> tuple[str | None, float, float, float]:
    dx, dy = x1 - x0, y1 - y0
    length = math.hypot(dx, dy)
    if length < 1.2 or length > 40.0:
        return None, 0.0, 0.0, 0.0
    mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    if abs(dy) <= max(1.0, 0.15 * length) and abs(dx) >= 1.5:
        return "h", mx, my, length
    if abs(dx) <= max(1.0, 0.15 * length) and abs(dy) >= 1.5:
        return "v", mx, my, length
    return None, 0.0, 0.0, 0.0


def detect_crosses(page: fitz.Page, page_num: int) -> list[Cross]:
    """Repere les intersections orthogonales (croisillons +) via get_drawings()."""
    segs_h: list[tuple[float, float, float]] = []
    segs_v: list[tuple[float, float, float]] = []

    for drawing in page.get_drawings() or []:
        items = drawing.get("items") or []
        # Segments explicites
        for it in items:
            op = it[0]
            if op == "l" and len(it) >= 3:
                p1, p2 = it[1], it[2]
                orient, mx, my, length = _segment_orientation(p1.x, p1.y, p2.x, p2.y)
                if orient == "h":
                    segs_h.append((mx, my, length))
                elif orient == "v":
                    segs_v.append((mx, my, length))
            elif op == "re" and len(it) >= 2:
                # Petits rectangles allonges = ticks possibles
                r = it[1]
                w, h = float(r.width), float(r.height)
                if w > h and 1.5 < w < 40 and h < 4:
                    segs_h.append((r.x0 + w / 2, r.y0 + h / 2, w))
                elif h > w and 1.5 < h < 40 and w < 4:
                    segs_v.append((r.x0 + w / 2, r.y0 + h / 2, h))

        # Chemins : les segments 'l' sont deja comptes ci-dessus

    # Appariement H/V proches → croix
    crosses_raw: list[tuple[float, float, float]] = []
    used_v: set[int] = set()
    for hx, hy, hl in segs_h:
        best_j = -1
        best_d = 1.8
        for j, (vx, vy, vl) in enumerate(segs_v):
            if j in used_v:
                continue
            d = math.hypot(hx - vx, hy - vy)
            if d < best_d:
                best_d = d
                best_j = j
        if best_j >= 0:
            vx, vy, vl = segs_v[best_j]
            used_v.add(best_j)
            crosses_raw.append(
                (0.5 * (hx + vx), 0.5 * (hy + vy), 0.5 * (hl + vl))
            )

    # Clustering spatial (deduplication)
    crosses_raw.sort(key=lambda c: (round(c[0], 1), round(c[1], 1)))
    clusters: list[Cross] = []
    for x, y, arm in crosses_raw:
        if clusters and math.hypot(x - clusters[-1].x, y - clusters[-1].y) < 2.5:
            # Fusionne dans le dernier
            last = clusters[-1]
            n = 2
            clusters[-1] = Cross(
                x=(last.x + x) / n,
                y=(last.y + y) / n,
                arm_len=max(last.arm_len, arm),
                page=page_num,
            )
            continue
        # Aussi comparer a tous (grille dense)
        merged = False
        for i, c in enumerate(clusters):
            if math.hypot(x - c.x, y - c.y) < 2.5:
                clusters[i] = Cross(
                    x=0.5 * (c.x + x),
                    y=0.5 * (c.y + y),
                    arm_len=max(c.arm_len, arm),
                    page=page_num,
                )
                merged = True
                break
        if not merged:
            clusters.append(Cross(x=x, y=y, arm_len=arm, page=page_num))

    # Filtre : ignorer les micro-symboles reseau (bras < 2.5) s'il y a des croix plus grandes
    if clusters:
        arms = [c.arm_len for c in clusters]
        med = float(np.median(arms))
        if med >= 3.0:
            clusters = [c for c in clusters if c.arm_len >= max(2.5, 0.5 * med)]
    return clusters


def extract_coord_labels(page: fitz.Page, page_num: int) -> list[CoordLabel]:
    """Extrait les libelles numeriques typiques L93 / CC / WebMercator / WGS84."""
    labels: list[CoordLabel] = []
    words = page.get_text("words") or []

    for w in words:
        x0, y0, x1, y1, text = w[0], w[1], w[2], w[3], w[4]
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        raw = str(text).strip()

        # Paire lon;lat Enedis dans un seul mot
        m_pair = re.fullmatch(
            r"([+-]?\d+[.,]\d{4,})\s*[;|/]\s*([+-]?\d+[.,]\d{4,})",
            raw.replace(" ", ""),
        )
        if m_pair:
            lon = _parse_number(m_pair.group(1))
            lat = _parse_number(m_pair.group(2))
            if (
                lon is not None
                and lat is not None
                and -5.5 <= lon <= 10
                and 41.0 <= lat <= 51.5
            ):
                labels.append(
                    CoordLabel(lon, "X", "WGS84", cx, cy, raw, page_num)
                )
                labels.append(
                    CoordLabel(lat, "Y", "WGS84", cx, cy + 0.01, raw, page_num)
                )
            continue

        # Mot isole : lon ou lat WGS84 (assez de decimales)
        m_wgs = re.fullmatch(r"[+-]?\d+[.,]\d{4,}", raw.replace(" ", ""))
        if m_wgs:
            val = _parse_number(raw)
            if val is not None:
                if -5.5 <= val <= 10.0 and abs(val) >= 0.1:
                    labels.append(
                        CoordLabel(val, "X", "WGS84", cx, cy, raw, page_num)
                    )
                    continue
                if 41.0 <= val <= 51.5:
                    labels.append(
                        CoordLabel(val, "Y", "WGS84", cx, cy, raw, page_num)
                    )
                    continue

        for m in NUM_RE.finditer(raw):
            val = _parse_number(m.group(1))
            if val is None:
                continue
            # Ignore les petits flottants (opacite, ratios…)
            if abs(val) < 1000 and "." in m.group(1):
                continue

            axis, hint = _classify_metric(val)
            if hint == "?":
                continue
            if hint == "L93" and abs(val) < 150_000:
                continue
            if any(ch.isalpha() for ch in raw) and hint != "CC":
                if not re.fullmatch(r"[\d\s.,+-]+", raw):
                    continue
            labels.append(CoordLabel(val, axis, hint, cx, cy, raw, page_num))

    return labels


def _pair_xy_labels(
    labels: list[CoordLabel],
) -> list[tuple[CoordLabel, CoordLabel, str]]:
    """Construit des paires (label_X, label_Y, crs_hint) spatialement proches."""
    xs = [lb for lb in labels if lb.axis == "X"]
    ys = [lb for lb in labels if lb.axis == "Y"]
    pairs: list[tuple[CoordLabel, CoordLabel, str]] = []
    used_y: set[int] = set()

    for xl in xs:
        best_i = -1
        best_score = 1e18
        for i, yl in enumerate(ys):
            if i in used_y:
                continue
            if xl.crs_hint != yl.crs_hint and not (
                xl.crs_hint == "?" or yl.crs_hint == "?"
            ):
                continue
            dist = math.hypot(xl.x - yl.x, xl.y - yl.y)
            col_bonus = 0.0 if abs(xl.x - yl.x) < 20 else 40.0
            row_bonus = 0.0 if abs(xl.y - yl.y) < 20 else 40.0
            score = dist + col_bonus + row_bonus
            if score < best_score:
                best_score = score
                best_i = i
        if best_i >= 0 and best_score < 150.0:
            yl = ys[best_i]
            used_y.add(best_i)
            hint = xl.crs_hint if xl.crs_hint != "?" else yl.crs_hint
            pairs.append((xl, yl, hint))
    return pairs


def _labels_form_compact_table(labels: list[CoordLabel], max_span: float = 80.0) -> bool:
    """True si tous les labels sont regroupes (table PR / cartouche)."""
    metric = [lb for lb in labels if lb.crs_hint in ("L93", "CC", "WEB", "WGS84")]
    if len(metric) < 2:
        return False
    xs = [lb.x for lb in metric]
    ys = [lb.y for lb in metric]
    return (max(xs) - min(xs)) < max_span and (max(ys) - min(ys)) < max_span * 2


def associate_crosses_to_coords(
    crosses: list[Cross],
    labels: list[CoordLabel],
    page_text: str = "",
) -> list[GcpPair]:
    """
    Associe croix ↔ couples (X,Y).

    - Table PR compacte : 1 GCP par paire de labels (pixel = position texte)
    - Carroyage : croix associee au couple / axes les plus proches
    """
    gcps: list[GcpPair] = []
    pairs = _pair_xy_labels(labels)
    table_mode = _labels_form_compact_table(labels)

    # Tables PR / cartouche : ne pas coller les croix reseau aux 3 PR
    if table_mode or (pairs and len(crosses) > 20 and len(pairs) <= 6):
        for xl, yl, hint in pairs:
            epsg = _epsg_for_hint(hint, page_text)
            gcps.append(
                GcpPair(
                    px=0.5 * (xl.x + yl.x),
                    py=0.5 * (xl.y + yl.y),
                    crs_x=xl.value,
                    crs_y=yl.value,
                    epsg=epsg,
                    source=f"label_pair:{hint}",
                    page=xl.page,
                )
            )
        return _dedupe_gcps(gcps)

    if pairs and len(crosses) < 2:
        for xl, yl, hint in pairs:
            epsg = _epsg_for_hint(hint, page_text)
            gcps.append(
                GcpPair(
                    px=0.5 * (xl.x + yl.x),
                    py=0.5 * (xl.y + yl.y),
                    crs_x=xl.value,
                    crs_y=yl.value,
                    epsg=epsg,
                    source=f"label_pair:{hint}",
                    page=xl.page,
                )
            )
        return _dedupe_gcps(gcps)

    used_pairs: set[int] = set()
    for cross in crosses:
        best_i = -1
        best_d = 60.0
        for i, (xl, yl, hint) in enumerate(pairs):
            if i in used_pairs:
                continue
            ax = 0.5 * (xl.x + yl.x)
            ay = 0.5 * (xl.y + yl.y)
            d_axis = math.hypot(cross.x - xl.x, cross.y - yl.y)
            d_mid = math.hypot(cross.x - ax, cross.y - ay)
            d = min(d_axis, d_mid)
            if d < best_d:
                best_d = d
                best_i = i
        if best_i >= 0:
            xl, yl, hint = pairs[best_i]
            # Un meme couple CRS ne doit servir qu'une fois
            used_pairs.add(best_i)
            epsg = _epsg_for_hint(hint, page_text)
            gcps.append(
                GcpPair(
                    px=cross.x,
                    py=cross.y,
                    crs_x=xl.value,
                    crs_y=yl.value,
                    epsg=epsg,
                    source=f"cross+pair:{hint}",
                    page=cross.page,
                )
            )

    if len(gcps) < 2:
        xs = [lb for lb in labels if lb.axis == "X" and lb.crs_hint != "WGS84"]
        ys = [lb for lb in labels if lb.axis == "Y" and lb.crs_hint != "WGS84"]
        if not xs or not ys:
            xs = [lb for lb in labels if lb.axis == "X"]
            ys = [lb for lb in labels if lb.axis == "Y"]
        seen_crs: set[tuple[float, float]] = set()
        for cross in crosses:
            if not xs or not ys:
                break
            xl = min(xs, key=lambda lb: abs(lb.x - cross.x) + 0.25 * abs(lb.y - cross.y))
            yl = min(ys, key=lambda lb: abs(lb.y - cross.y) + 0.25 * abs(lb.x - cross.x))
            if abs(xl.x - cross.x) > 80 and abs(yl.y - cross.y) > 80:
                continue
            key = (round(xl.value, 3), round(yl.value, 3))
            if key in seen_crs:
                continue
            seen_crs.add(key)
            hint = xl.crs_hint if xl.crs_hint != "?" else yl.crs_hint
            epsg = _epsg_for_hint(hint, page_text)
            gcps.append(
                GcpPair(
                    px=cross.x,
                    py=cross.y,
                    crs_x=xl.value,
                    crs_y=yl.value,
                    epsg=epsg,
                    source=f"cross+axes:{hint}",
                    page=cross.page,
                )
            )

    return _dedupe_gcps(gcps)


def _dedupe_gcps(gcps: list[GcpPair]) -> list[GcpPair]:
    out: list[GcpPair] = []
    for g in gcps:
        dup = False
        for h in out:
            if (
                abs(g.px - h.px) < 1.0
                and abs(g.py - h.py) < 1.0
                and abs(g.crs_x - h.crs_x) < 0.05
                and abs(g.crs_y - h.crs_y) < 0.05
            ):
                dup = True
                break
        if not dup:
            out.append(g)
    return out


# ---------------------------------------------------------------------------
# Affine + projection
# ---------------------------------------------------------------------------

def fit_affine_pdf_to_crs(
    gcps: list[GcpPair],
) -> tuple[np.ndarray | None, float | None, list[bool]]:
    """
    Affine 2x3 : [crs_x, crs_y]^T = A @ [px, py, 1]^T
    Retourne (A, rms_m, inlier_mask).
    """
    if len(gcps) < 2:
        return None, None, []

    # Homogeneiser EPSG (majorite)
    epsg_counts: dict[int, int] = {}
    for g in gcps:
        epsg_counts[g.epsg] = epsg_counts.get(g.epsg, 0) + 1
    epsg = max(epsg_counts, key=epsg_counts.get)  # type: ignore[arg-type]
    pts = [g for g in gcps if g.epsg == epsg]
    if len(pts) < 2:
        pts = list(gcps)

    src = np.float64([[g.px, g.py] for g in pts])
    dst = np.float64([[g.crs_x, g.crs_y] for g in pts])

    if len(pts) == 2:
        # Similitude exacte 2 points (translation + scale + rotation)
        p0, p1 = src[0], src[1]
        q0, q1 = dst[0], dst[1]
        vp = p1 - p0
        vq = q1 - q0
        lp = math.hypot(float(vp[0]), float(vp[1]))
        lq = math.hypot(float(vq[0]), float(vq[1]))
        if lp < 1e-9:
            return None, None, [False, False]
        scale = lq / lp
        ang_p = math.atan2(float(vp[1]), float(vp[0]))
        ang_q = math.atan2(float(vq[1]), float(vq[0]))
        theta = ang_q - ang_p
        c, s = math.cos(theta) * scale, math.sin(theta) * scale
        # PDF Y down vs CRS Y up : souvent reflection — teste les deux
        candidates = []
        for mirror in (1.0, -1.0):
            # R * [px, mirror*py]
            a = c
            b = -s * mirror
            d = s
            e = c * mirror
            tx = float(q0[0] - (a * p0[0] + b * p0[1]))
            ty = float(q0[1] - (d * p0[0] + e * p0[1]))
            A = np.array([[a, b, tx], [d, e, ty]], dtype=np.float64)
            pred = (A @ np.vstack([src.T, np.ones(len(src))])).T
            rms = float(np.sqrt(np.mean(np.sum((pred - dst) ** 2, axis=1))))
            candidates.append((rms, A))
        candidates.sort(key=lambda t: t[0])
        A = candidates[0][1]
        rms = candidates[0][0]
        return A, rms, [True, True]

    # >= 3 points : estimateAffinePartial2D puis affine complete
    try:
        import cv2

        M, inliers = cv2.estimateAffinePartial2D(
            src.reshape(-1, 1, 2),
            dst.reshape(-1, 1, 2),
            method=cv2.RANSAC,
            ransacReprojThreshold=2.5,
            maxIters=4000,
            confidence=0.995,
        )
        if M is None:
            return None, None, []
        mask = [bool(x) for x in (inliers.ravel().tolist() if inliers is not None else [True] * len(pts))]
        if sum(mask) >= 3:
            src_i = src[np.array(mask)]
            dst_i = dst[np.array(mask)]
            M2, inl2 = cv2.estimateAffine2D(
                src_i.reshape(-1, 1, 2),
                dst_i.reshape(-1, 1, 2),
                method=cv2.RANSAC,
                ransacReprojThreshold=2.0,
            )
            if M2 is not None:
                M = M2
        pred = (M @ np.vstack([src.T, np.ones(len(src))])).T
        rms = float(np.sqrt(np.mean(np.sum((pred - dst) ** 2, axis=1))))
        return np.asarray(M, dtype=np.float64), rms, mask
    except Exception:
        # Moindres carres sans OpenCV
        ones = np.ones((len(src), 1))
        X = np.hstack([src, ones])
        try:
            Ax, _, _, _ = np.linalg.lstsq(X, dst[:, 0], rcond=None)
            Ay, _, _, _ = np.linalg.lstsq(X, dst[:, 1], rcond=None)
            A = np.vstack([Ax, Ay])
            pred = X @ A.T
            rms = float(np.sqrt(np.mean(np.sum((pred - dst) ** 2, axis=1))))
            return A, rms, [True] * len(pts)
        except Exception:
            return None, None, []


def apply_affine(A: np.ndarray, px: float, py: float) -> tuple[float, float]:
    x = float(A[0, 0] * px + A[0, 1] * py + A[0, 2])
    y = float(A[1, 0] * px + A[1, 1] * py + A[1, 2])
    return x, y


def affine_metrics(A: np.ndarray) -> tuple[float, float, float]:
    """mpp_x, mpp_y, rotation_deg."""
    mpp_x = math.hypot(float(A[0, 0]), float(A[1, 0]))
    mpp_y = math.hypot(float(A[0, 1]), float(A[1, 1]))
    rot = math.degrees(math.atan2(float(A[1, 0]), float(A[0, 0])))
    return mpp_x, mpp_y, rot


def corners_wgs84(
    A: np.ndarray,
    page_rect: fitz.Rect,
    epsg: int,
    useful_margin: float = 0.04,
) -> tuple[dict, dict]:
    """Projette les 4 coins de l'emprise utile (hors marges) en WGS84."""
    if Transformer is None:
        raise RuntimeError("pyproj requis (pip install pyproj)")

    w, h = float(page_rect.width), float(page_rect.height)
    mx, my = w * useful_margin, h * useful_margin
    pix = {
        "NW": (mx, my),
        "NE": (w - mx, my),
        "SE": (w - mx, h - my),
        "SW": (mx, h - my),
    }
    crs_pts = {k: apply_affine(A, u, v) for k, (u, v) in pix.items()}

    if epsg == 4326:
        corners = {
            k: {"longitude": xy[0], "latitude": xy[1]} for k, xy in crs_pts.items()
        }
    else:
        to_wgs = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
        corners = {}
        for k, (x, y) in crs_pts.items():
            lon, lat = to_wgs.transform(x, y)
            corners[k] = {"longitude": float(lon), "latitude": float(lat)}

    lons = [c["longitude"] for c in corners.values()]
    lats = [c["latitude"] for c in corners.values()]
    bounds = {
        "west": min(lons),
        "south": min(lats),
        "east": max(lons),
        "north": max(lats),
    }
    return bounds, corners


# ---------------------------------------------------------------------------
# Pipeline page / PDF
# ---------------------------------------------------------------------------

def calibrate_page(page: fitz.Page, page_num: int) -> PageCalib:
    result = PageCalib(page=page_num)
    crosses = detect_crosses(page, page_num)
    labels = extract_coord_labels(page, page_num)
    result.n_crosses = len(crosses)
    result.n_labels = len(labels)
    result.labels_preview = [
        f"{lb.crs_hint}:{lb.axis}={lb.value:g}" for lb in labels[:12]
    ]

    if not labels:
        result.notes.append("aucun libelle de coordonnees projetees")
        if crosses:
            result.notes.append(f"{len(crosses)} croix vectorielles sans label")
        return result

    page_text = page.get_text("text") or ""
    gcps = associate_crosses_to_coords(crosses, labels, page_text)
    result.n_gcps = len(gcps)
    result.gcps = [asdict(g) for g in gcps]

    if len(gcps) < 2:
        result.notes.append(f"GCP insuffisants ({len(gcps)}) — besoin >= 2")
        return result

    # Span pixel des GCP : trop petit = table cartouche, pas un carroyage carte
    span_x = max(g.px for g in gcps) - min(g.px for g in gcps)
    span_y = max(g.py for g in gcps) - min(g.py for g in gcps)
    if span_x < 40 and span_y < 40:
        result.notes.append(
            f"GCP concentres ({span_x:.0f}×{span_y:.0f} pt) — "
            "table/cartouche, pas de carroyage carte"
        )
        # On calcule quand meme l'affine pour le rapport, mais ok=False
        cartouche_only = True
    else:
        cartouche_only = False

    # Preferer L93 si present
    l93 = [g for g in gcps if g.epsg == 2154]
    if len(l93) >= 2:
        gcps_fit = l93
        result.notes.append("calage sur Lambert-93 (EPSG:2154)")
    else:
        counts: dict[int, int] = {}
        for g in gcps:
            counts[g.epsg] = counts.get(g.epsg, 0) + 1
        epsg_major = max(counts, key=counts.get)  # type: ignore[arg-type]
        gcps_fit = [g for g in gcps if g.epsg == epsg_major]
        result.notes.append(f"calage sur EPSG:{epsg_major} (L93 absent ou < 2 GCP)")

    A, rms, mask = fit_affine_pdf_to_crs(gcps_fit)
    if A is None:
        result.notes.append("echec estimation affine")
        return result

    mpp_x, mpp_y, rot = affine_metrics(A)
    epsg = gcps_fit[0].epsg
    result.epsg = epsg
    result.affine_2x3 = A.tolist()
    result.meters_per_point = float(0.5 * (mpp_x + mpp_y))
    result.rotation_deg = float(rot)
    result.rms_m = float(rms) if rms is not None else None
    result.rms_mm = float(rms * 1000.0) if rms is not None else None
    result.method = f"vector_affine_{len(gcps_fit)}gcp"

    mpp = result.meters_per_point or 0.0
    if epsg != 4326 and (mpp < 1e-4 or mpp > 50.0):
        result.notes.append(f"mpp aberrant ({mpp:.6g} m/pt) — calage rejete")
        result.ok = False
        return result
    if epsg == 4326 and mpp < 1e-10:
        result.notes.append("affine WGS84 degeneree")
        result.ok = False
        return result

    try:
        bounds, corners = corners_wgs84(A, page.rect, epsg)
        result.bounds_wgs84 = bounds
        result.corners_wgs84 = corners
        bw = abs(bounds["east"] - bounds["west"])
        bh = abs(bounds["north"] - bounds["south"])
        if bw < 1e-7 and bh < 1e-7:
            result.notes.append("emprise WGS84 degeneree")
            result.ok = False
            return result
    except Exception as exc:
        result.notes.append(f"projection WGS84 : {exc}")

    if cartouche_only:
        result.ok = False
        result.notes.append("validation refusee (GCP cartouche uniquement)")
    elif result.rms_mm is not None:
        if result.rms_mm <= 10:
            result.notes.append(f"precision millimetrique (RMS={result.rms_mm:.1f} mm)")
            result.ok = True
        elif result.rms_mm <= 100:
            result.notes.append(f"precision centimetrique (RMS={result.rms_mm:.1f} mm)")
            result.ok = True
        elif result.rms_mm <= 1000:
            result.notes.append(f"precision decimetrique (RMS={result.rms_mm/10:.1f} cm)")
            result.ok = len(gcps_fit) >= 3
        else:
            result.notes.append(f"RMS eleve ({result.rms_mm/1000:.2f} m) — calage douteux")
            result.ok = False
    else:
        result.ok = len(gcps_fit) >= 2

    result.notes.append(f"inliers={sum(mask)}/{len(mask)}")
    return result


def detect_operator(name: str) -> str:
    u = name.upper()
    for key, label in (
        ("ENEDIS", "Enedis"),
        ("ORANGE", "Orange"),
        ("SDEEG", "SDEEG"),
        ("GRDF", "GRDF"),
        ("REGIE-EAU", "Regie Eau Bordeaux"),
        ("EAU", "Eau"),
    ):
        if key in u:
            return label
    return "Inconnu"


def calibrate_pdf(pdf_path: Path) -> PdfReport:
    doc = fitz.open(pdf_path)
    page_count = doc.page_count
    pages: list[PageCalib] = []
    try:
        for i in range(page_count):
            page = doc.load_page(i)
            drawings = page.get_drawings() or []
            if len(drawings) < 3:
                labels = extract_coord_labels(page, i + 1)
                if len(labels) < 2:
                    continue
            calib = calibrate_page(page, i + 1)
            if calib.n_crosses or calib.n_labels or calib.n_gcps:
                pages.append(calib)
    finally:
        doc.close()

    best = None
    scored = [p for p in pages if p.n_gcps >= 2]
    if scored:
        best = min(
            scored,
            key=lambda p: (
                0 if p.ok else 1,
                p.rms_mm if p.rms_mm is not None else 1e12,
                -p.n_gcps,
            ),
        )
    elif pages:
        best = max(pages, key=lambda p: (p.n_crosses, p.n_labels))

    return PdfReport(
        pdf=pdf_path.name,
        operator=detect_operator(pdf_path.name),
        pages_scanned=page_count,
        best=best,
        pages=pages,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _fmt_rms(calib: PageCalib) -> str:
    if calib.rms_mm is None:
        return "—"
    if calib.rms_mm < 10:
        return f"{calib.rms_mm:.2f} mm"
    if calib.rms_mm < 1000:
        return f"{calib.rms_mm / 10:.2f} cm"
    return f"{calib.rms_mm / 1000:.3f} m"


def main(argv: list[str] | None = None) -> int:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Calage vectoriel carroyage / Lambert-93 (PyMuPDF)."
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        default=None,
        help="PDF unique (defaut: tous les PDF de data/)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=root / ".workdir" / "vector_grid_calib",
    )
    args = parser.parse_args(argv)

    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.pdf:
        pdfs = [args.pdf.resolve()]
    else:
        data = root / "data"
        pdfs = sorted(data.glob("*.pdf")) if data.is_dir() else []

    if not pdfs:
        print("Aucun PDF a analyser.", file=sys.stderr)
        return 1

    print("--- vector_grid_calibrator ---", flush=True)
    print(f"PDF : {len(pdfs)} fichier(s)\n", flush=True)

    reports: list[dict[str, Any]] = []

    for pdf in pdfs:
        if not pdf.is_file():
            print(f"• introuvable : {pdf}", flush=True)
            continue
        print(f"• {detect_operator(pdf.name)} — {pdf.name}", flush=True)
        try:
            report = calibrate_pdf(pdf)
        except Exception as exc:
            print(f"  [erreur] {exc}", flush=True)
            reports.append({"pdf": pdf.name, "error": str(exc)})
            continue

        # Stats globales
        total_crosses = sum(p.n_crosses for p in report.pages)
        total_labels = sum(p.n_labels for p in report.pages)
        print(
            f"  Pages analysees : {report.pages_scanned}  "
            f"| croix vectorielles : {total_crosses}  "
            f"| libelles coords : {total_labels}",
            flush=True,
        )

        # Top pages par croix / labels
        interesting = sorted(
            report.pages,
            key=lambda p: (p.n_gcps, p.n_crosses, p.n_labels),
            reverse=True,
        )[:4]
        for p in interesting:
            labs = ", ".join(p.labels_preview[:6]) or "—"
            print(
                f"  p{p.page}: croix={p.n_crosses}  labels={p.n_labels}  "
                f"GCP={p.n_gcps}  [{labs}]",
                flush=True,
            )

        best = report.best
        if best and best.n_gcps >= 2 and best.affine_2x3:
            status = "VALIDE" if best.ok else "FAIBLE"
            print(
                f"  → Meilleur calage p{best.page} [{status}]  "
                f"EPSG:{best.epsg}  GCP={best.n_gcps}  "
                f"RMS={_fmt_rms(best)}  "
                f"mpp={best.meters_per_point:.5f} m/pt  "
                f"rot={best.rotation_deg:+.3f}°",
                flush=True,
            )
            if best.bounds_wgs84:
                b = best.bounds_wgs84
                print(
                    f"    Emprise WGS84 : "
                    f"W={b['west']:.6f} S={b['south']:.6f} "
                    f"E={b['east']:.6f} N={b['north']:.6f}",
                    flush=True,
                )
            for note in best.notes[:4]:
                print(f"    · {note}", flush=True)
        else:
            print(
                "  → Pas de calage affine (croix/labels L93 insuffisants sur ce PDF)",
                flush=True,
            )

        payload = {
            "pdf": report.pdf,
            "operator": report.operator,
            "pages_scanned": report.pages_scanned,
            "total_crosses": total_crosses,
            "total_labels": total_labels,
            "best": asdict(best) if best else None,
            "pages": [asdict(p) for p in report.pages],
        }
        reports.append(payload)
        print(flush=True)

    # Recapitulatif
    print("=== Recapitulatif calage vectoriel ===", flush=True)
    print(
        f"{'Concessionnaire':<22} {'Croix':>6} {'Labels':>7} {'GCP':>4} "
        f"{'EPSG':>6} {'RMS':>12}  Statut",
        flush=True,
    )
    print("-" * 78, flush=True)
    for r in reports:
        if r.get("error"):
            print(f"{r.get('pdf','?'):<22} erreur: {r['error']}", flush=True)
            continue
        best = r.get("best") or {}
        op = r.get("operator", "?")
        crosses = r.get("total_crosses", 0)
        labels = r.get("total_labels", 0)
        gcp = best.get("n_gcps", 0) if best else 0
        epsg = best.get("epsg") or "—"
        if best and best.get("rms_mm") is not None:
            tmp = PageCalib(page=0, rms_mm=best["rms_mm"])
            rms_s = _fmt_rms(tmp)
        else:
            rms_s = "—"
        if best and best.get("ok"):
            statut = "VALIDE"
        elif gcp >= 2:
            statut = "FAIBLE"
        else:
            statut = "N/A"
        print(
            f"{op:<22} {crosses:6d} {labels:7d} {gcp:4d} {str(epsg):>6} "
            f"{rms_s:>12}  {statut}",
            flush=True,
        )
    print("-" * 78, flush=True)

    out_json = out_dir / "vector_grid_report.json"
    out_json.write_text(
        json.dumps(reports, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(f"Rapport JSON : {out_json}", flush=True)
    print("--- Termine ---", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
