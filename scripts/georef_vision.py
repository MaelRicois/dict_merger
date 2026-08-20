#!/usr/bin/env python3
"""
Detection vision / OCR des mires et croix de carroyage + calage GCP.

Pipeline :
  1. Detecte les croix (+) et mires geodesiques (cercle+croix) via OpenCV
  2. OCR des coordonnees metriques dans un ROI autour de chaque candidat
  3. Filtre les valeurs aberrantes (coherent avec le CRS)
  4. Estime une affine partielle (RANSAC) pixel -> CRS
  5. Derive emprise WGS84 + metadonnees JSON

Fallback : si < 3 GCP valides, le caller doit utiliser le calage cartouche.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import cv2
import numpy as np

try:
    from detect_crs import (
        score_xy_in_crs,
        to_wgs84,
        validate_xy_pair,
    )
except ImportError:  # pragma: no cover
    from scripts.detect_crs import (  # type: ignore
        score_xy_in_crs,
        to_wgs84,
        validate_xy_pair,
    )

EARTH_RADIUS = 6378137.0
MAX_LAT = 85.05112878


@dataclass
class Gcp:
    u: float  # pixel x
    v: float  # pixel y
    x: float  # CRS easting (ou lon si 4326)
    y: float  # CRS northing (ou lat)
    score: float = 1.0
    source: str = "vision"
    label: str | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


@dataclass
class GeorefResult:
    ok: bool
    method: str
    epsg: int
    gcps: list[Gcp] = field(default_factory=list)
    affine_2x3: list[list[float]] | None = None  # pixel -> CRS (x,y)
    inlier_mask: list[bool] = field(default_factory=list)
    rms_m: float | None = None
    meters_per_pixel: float | None = None
    rotation_deg: float | None = None
    bounds_wgs84: dict | None = None
    corners_wgs84: dict | None = None
    maplibre_coordinates: list | None = None
    notes: list[str] = field(default_factory=list)

    def to_meta(self) -> dict:
        """Bloc JSON a fusionner dans le meta du calque."""
        return {
            "georef_method": self.method,
            "georef_ok": self.ok,
            "crs_source": f"EPSG:{self.epsg}",
            "projected_crs": f"EPSG:{self.epsg}",
            "gcps": [g.to_dict() for g in self.gcps],
            "affine_pixel_to_crs": self.affine_2x3,
            "affine_inliers": self.inlier_mask,
            "georef_rms_m": self.rms_m,
            "meters_per_pixel": self.meters_per_pixel,
            "georef_rotation_deg": self.rotation_deg,
            "bounds_wgs84": self.bounds_wgs84,
            "corners_wgs84": self.corners_wgs84,
            "maplibre_coordinates": self.maplibre_coordinates,
            "georef_notes": self.notes,
        }


_OCR = None


def _get_ocr():
    global _OCR
    if _OCR is not None:
        return _OCR
    try:
        from rapidocr_onnxruntime import RapidOCR

        _OCR = RapidOCR()
        return _OCR
    except ImportError as exc:
        raise RuntimeError(
            "rapidocr-onnxruntime requis pour georef_vision. "
            "pip install rapidocr-onnxruntime"
        ) from exc


def mercator_to_lonlat(x: float, y: float) -> tuple[float, float]:
    lon = math.degrees(x / EARTH_RADIUS)
    lat = math.degrees(2 * math.atan(math.exp(y / EARTH_RADIUS)) - math.pi / 2)
    return lon, lat


def lonlat_to_mercator(lon: float, lat: float) -> tuple[float, float]:
    lat = max(min(lat, MAX_LAT), -MAX_LAT)
    x = math.radians(lon) * EARTH_RADIUS
    y = math.log(math.tan(math.pi / 4 + math.radians(lat) / 2)) * EARTH_RADIUS
    return x, y


# ---------------------------------------------------------------------------
# Detection croix / mires
# ---------------------------------------------------------------------------


def _cross_template(size: int = 31, arm: int = 11, thickness: int = 2) -> np.ndarray:
    t = np.full((size, size), 255, np.uint8)
    c = size // 2
    cv2.line(t, (c, c - arm), (c, c + arm), 0, thickness)
    cv2.line(t, (c - arm, c), (c + arm, c), 0, thickness)
    return t


def _mire_template(size: int = 41, radius: int = 14, arm: int = 10) -> np.ndarray:
    t = np.full((size, size), 255, np.uint8)
    c = size // 2
    cv2.circle(t, (c, c), radius, 0, 2)
    cv2.line(t, (c, c - arm), (c, c + arm), 0, 2)
    cv2.line(t, (c - arm, c), (c + arm, c), 0, 2)
    cv2.circle(t, (c, c), 2, 0, -1)
    return t


def _nms_peaks(
    response: np.ndarray,
    thr: float,
    templ_w: int,
    templ_h: int,
    min_dist: float = 40.0,
    max_n: int = 60,
) -> list[tuple[float, float, float]]:
    ys, xs = np.where(response >= thr)
    if len(xs) == 0:
        return []
    scores = response[ys, xs]
    order = np.argsort(-scores)
    kept: list[tuple[float, float, float]] = []
    for idx in order:
        if len(kept) >= max_n:
            break
        x = float(xs[idx] + templ_w / 2.0)
        y = float(ys[idx] + templ_h / 2.0)
        sc = float(scores[idx])
        if any((x - kx) ** 2 + (y - ky) ** 2 < min_dist**2 for kx, ky, _ in kept):
            continue
        kept.append((x, y, sc))
    return kept


def detect_crosses(
    img_bgr: np.ndarray,
    max_n: int = 50,
    thr: float = 0.55,
) -> list[tuple[float, float, float, str]]:
    """
    Retourne [(u, v, score, kind)] kind in {'cross','mire'}.
    """
    if img_bgr.ndim == 3:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = img_bgr

    results: list[tuple[float, float, float, str]] = []
    for kind, templ in (
        ("cross", _cross_template(31, 11, 2)),
        ("cross", _cross_template(21, 7, 1)),
        ("mire", _mire_template(41, 14, 10)),
        ("mire", _mire_template(51, 18, 12)),
    ):
        res = cv2.matchTemplate(gray, templ, cv2.TM_CCOEFF_NORMED)
        peaks = _nms_peaks(res, thr=thr, templ_w=templ.shape[1], templ_h=templ.shape[0], max_n=max_n)
        for x, y, sc in peaks:
            results.append((x, y, sc, kind))

    # NMS global
    results.sort(key=lambda t: -t[2])
    kept: list[tuple[float, float, float, str]] = []
    for x, y, sc, kind in results:
        if any((x - kx) ** 2 + (y - ky) ** 2 < 35**2 for kx, ky, _, _ in kept):
            continue
        kept.append((x, y, sc, kind))
        if len(kept) >= max_n:
            break
    return kept


# ---------------------------------------------------------------------------
# OCR autour des croix / sur les bandes de carroyage
# ---------------------------------------------------------------------------


_NUM_RE = re.compile(
    r"(?<![\d.])(-?\d{1,3}(?:[ \u00a0]?\d{3})+(?:[.,]\d+)?|-?\d{4,7}(?:[.,]\d+)?)(?![\d])"
)


def _parse_metric_number(raw: str) -> float | None:
    s = raw.strip().replace("\u00a0", " ").replace(" ", "")
    s = s.replace(",", ".")
    s = re.sub(r"[^0-9.\-]", "", s)
    if not s or s in ("-", ".", "-."):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _ocr_numbers_in_roi(img_bgr: np.ndarray, ocr) -> list[tuple[float, float, float, float]]:
    """
    Retourne [(value, cx, cy, conf)] dans le referentiel du ROI.
    """
    if img_bgr.size == 0:
        return []
    h, w = img_bgr.shape[:2]
    # Upscale pour petits labels
    scale = 2.0 if max(h, w) < 400 else 1.5
    big = cv2.resize(img_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    try:
        res, _ = ocr(big)
    except Exception:
        return []
    out: list[tuple[float, float, float, float]] = []
    for it in res or []:
        txt = str(it[1])
        conf = float(it[2]) if len(it) > 2 else 0.5
        box = it[0]
        cx = ((box[0][0] + box[2][0]) / 2.0) / scale
        cy = ((box[0][1] + box[2][1]) / 2.0) / scale
        for m in _NUM_RE.finditer(txt):
            val = _parse_metric_number(m.group(1))
            if val is None:
                continue
            # Ignore annees / petits entiers
            if abs(val) < 100 and abs(val) == int(abs(val)):
                continue
            out.append((val, float(cx), float(cy), conf))
    return out


def ocr_coords_near_point(
    img_bgr: np.ndarray,
    u: float,
    v: float,
    epsg: int,
    ocr=None,
    roi_half: int = 90,
) -> tuple[float, float] | None:
    """
    Lit jusqu'a 2 nombres metriques proches d'une croix et les assigne a (X,Y).
    """
    ocr = ocr or _get_ocr()
    h, w = img_bgr.shape[:2]
    x0 = max(0, int(u) - roi_half)
    y0 = max(0, int(v) - roi_half)
    x1 = min(w, int(u) + roi_half)
    y1 = min(h, int(v) + roi_half)
    roi = img_bgr[y0:y1, x0:x1]
    nums = _ocr_numbers_in_roi(roi, ocr)
    if len(nums) < 2:
        # Essai ROI plus large
        if roi_half < 140:
            return ocr_coords_near_point(img_bgr, u, v, epsg, ocr, roi_half=140)
        return None

    # Prend les 2 meilleurs scores, en privilegiant une paire X/Y coherente
    nums_sorted = sorted(nums, key=lambda t: -t[3])
    best: tuple[float, float, float] | None = None  # x,y,score
    for i in range(len(nums_sorted)):
        for j in range(i + 1, min(len(nums_sorted), i + 6)):
            a, b = nums_sorted[i][0], nums_sorted[j][0]
            # Heuristique : |X| et |Y| du meme ordre mais distincts
            if abs(a - b) < 1.0:
                continue
            for x_c, y_c in ((a, b), (b, a)):
                xx, yy, swapped, sc = validate_xy_pair(x_c, y_c, epsg)
                if sc < 0.45:
                    continue
                pair_sc = sc * 0.5 * (nums_sorted[i][3] + nums_sorted[j][3])
                if best is None or pair_sc > best[2]:
                    best = (xx, yy, pair_sc)
    if best is None:
        return None
    return best[0], best[1]


def extract_margin_axis_ticks(
    img_bgr: np.ndarray,
    epsg: int,
    ocr=None,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """
    OCR des mires de bord (style SDEEG) :
      - Y (northing) sur bande gauche
      - X (easting) sur bande haute (texte vertical)
    Retourne (x_ticks[(merc_or_x, px)], y_ticks[(merc_or_y, py)]).
    """
    ocr = ocr or _get_ocr()
    h, w = img_bgr.shape[:2]

    # --- Y ticks (gauche) ---
    y0, y1 = 0, int(h * 0.80)
    x0, x1 = 0, min(300, int(w * 0.12))
    left = img_bgr[y0:y1, x0:x1]
    y_ticks: list[tuple[float, float]] = []
    for val, cx, cy, conf in _ocr_numbers_in_roi(left, ocr):
        if conf < 0.35:
            continue
        # Northing typique
        if score_xy_in_crs(0.0 if epsg == 4326 else 500_000.0, val, epsg) < 0.3 and epsg != 3857:
            # Pour 3857, Y ~ 5e6
            if not (4.5e6 <= abs(val) <= 7.5e6):
                continue
        elif epsg == 3857 and not (4.5e6 <= abs(val) <= 7.5e6):
            continue
        py = cy + y0
        y_ticks.append((float(val), float(py)))

    # Dedup
    y_ticks.sort(key=lambda t: t[1])
    y_clean: list[tuple[float, float]] = []
    for v, py in y_ticks:
        if y_clean and abs(py - y_clean[-1][1]) < 35:
            continue
        y_clean.append((v, py))

    # --- X ticks (haut, rotation 90 CW puis remap) ---
    ty0, ty1 = 20, min(320, int(h * 0.14))
    tx0, tx1 = 150, int(w * 0.80)
    top = img_bgr[ty0:ty1, tx0:tx1]
    th, tw = top.shape[:2]
    rot = cv2.rotate(top, cv2.ROTATE_90_CLOCKWISE)
    x_ticks: list[tuple[float, float]] = []
    for val, ncx, ncy, conf in _ocr_numbers_in_roi(rot, ocr):
        if conf < 0.35:
            continue
        if epsg == 3857:
            if not (-2.0e5 <= val <= 1.2e6):
                continue
        else:
            # Easting generique
            if abs(val) < 1000:
                continue
        # Remap : old_x = ncy (corrige orientation est a droite)
        old_x = ncy
        full_x = tx0 + old_x
        x_ticks.append((float(val), float(full_x)))

    x_ticks.sort(key=lambda t: t[1])
    x_clean: list[tuple[float, float]] = []
    for v, px in x_ticks:
        if x_clean and abs(px - x_clean[-1][1]) < 35:
            continue
        x_clean.append((v, px))

    return x_clean, y_clean


def gcps_from_axis_ticks(
    x_ticks: list[tuple[float, float]],
    y_ticks: list[tuple[float, float]],
) -> list[Gcp]:
    """
    Construit une grille de GCP en croisant mires X et Y (carroyage orthogonal).
    """
    if len(x_ticks) < 2 or len(y_ticks) < 2:
        return []
    gcps: list[Gcp] = []
    # Sous-echantillonne pour limiter (coins + milieu)
    xs = x_ticks
    ys = y_ticks
    if len(xs) > 4:
        xs = [xs[0], xs[len(xs) // 3], xs[(2 * len(xs)) // 3], xs[-1]]
    if len(ys) > 4:
        ys = [ys[0], ys[len(ys) // 3], ys[(2 * len(ys)) // 3], ys[-1]]
    for xv, px in xs:
        for yv, py in ys:
            gcps.append(
                Gcp(u=px, v=py, x=xv, y=yv, score=0.85, source="axis_ticks")
            )
    return gcps


def extract_gcps_from_image(
    img_bgr: np.ndarray,
    epsg: int,
    max_crosses: int = 40,
    prefer_margins: bool = True,
) -> list[Gcp]:
    """
    Pipeline complet : marges (si carroyage) + croix locales.
    """
    ocr = _get_ocr()
    gcps: list[Gcp] = []

    if prefer_margins:
        x_ticks, y_ticks = extract_margin_axis_ticks(img_bgr, epsg, ocr=ocr)
        gcps.extend(gcps_from_axis_ticks(x_ticks, y_ticks))

    crosses = detect_crosses(img_bgr, max_n=max_crosses)
    for u, v, sc, kind in crosses:
        pair = ocr_coords_near_point(img_bgr, u, v, epsg, ocr=ocr)
        if pair is None:
            continue
        x, y = pair
        gcps.append(
            Gcp(u=u, v=v, x=x, y=y, score=float(sc), source=f"cross_{kind}")
        )

    return filter_outlier_gcps(gcps, epsg)


def filter_outlier_gcps(gcps: list[Gcp], epsg: int) -> list[Gcp]:
    """Filtre scores CRS faibles + outliers statistiques sur X/Y."""
    if not gcps:
        return []
    kept: list[Gcp] = []
    for g in gcps:
        xx, yy, swapped, sc = validate_xy_pair(g.x, g.y, epsg)
        if sc < 0.35:
            continue
        kept.append(
            Gcp(
                u=g.u,
                v=g.v,
                x=xx,
                y=yy,
                score=g.score * sc,
                source=g.source + ("_swapped" if swapped else ""),
                label=g.label,
            )
        )
    if len(kept) < 3:
        return kept

    xs = np.array([g.x for g in kept], dtype=np.float64)
    ys = np.array([g.y for g in kept], dtype=np.float64)
    # Ecarte les points hors 3*IQR
    def _inlier_mask(arr: np.ndarray) -> np.ndarray:
        q1, q3 = np.percentile(arr, [25, 75])
        iqr = max(1.0, q3 - q1)
        lo, hi = q1 - 3 * iqr, q3 + 3 * iqr
        return (arr >= lo) & (arr <= hi)

    mask = _inlier_mask(xs) & _inlier_mask(ys)
    return [g for g, m in zip(kept, mask) if m]


# ---------------------------------------------------------------------------
# Transformation affine / emprise
# ---------------------------------------------------------------------------


def fit_affine_ransac(
    gcps: list[Gcp],
    ransac_thresh_m: float = 2.5,
) -> tuple[np.ndarray | None, list[bool], float | None]:
    """
    Estime affine partielle 2x3 : [x_crs, y_crs]^T ≈ A @ [u, v, 1]^T
    via cv2.estimateAffinePartial2D (similitude) puis raffine full affine
    si assez d'inliers.
    Retourne (M 2x3, inlier_mask, rms_m).
    """
    if len(gcps) < 2:
        return None, [], None

    src = np.float32([[g.u, g.v] for g in gcps])
    dst = np.float32([[g.x, g.y] for g in gcps])

    M, inliers = cv2.estimateAffinePartial2D(
        src,
        dst,
        method=cv2.RANSAC,
        ransacReprojThreshold=float(ransac_thresh_m),
        maxIters=4000,
        confidence=0.995,
        refineIters=10,
    )
    if M is None:
        # Fallback least-squares simple (au moins 3 pts)
        if len(gcps) >= 3:
            M, _ = cv2.estimateAffine2D(src, dst, method=cv2.LMEDS)
        if M is None:
            return None, [], None
        inliers = np.ones((len(gcps), 1), dtype=np.uint8)

    mask = [bool(int(v[0])) for v in inliers]
    # Si assez d'inliers, affine complete (anisotropie d'echelle)
    inlier_gcps = [g for g, m in zip(gcps, mask) if m]
    if len(inlier_gcps) >= 3:
        src_i = np.float32([[g.u, g.v] for g in inlier_gcps])
        dst_i = np.float32([[g.x, g.y] for g in inlier_gcps])
        M_full, _ = cv2.estimateAffine2D(src_i, dst_i, method=cv2.LMEDS)
        if M_full is not None:
            M = M_full

    # RMS sur inliers
    errs = []
    for g, m in zip(gcps, mask):
        if not m:
            continue
        pred = M @ np.array([g.u, g.v, 1.0], dtype=np.float64)
        errs.append(math.hypot(pred[0] - g.x, pred[1] - g.y))
    rms = float(np.sqrt(np.mean(np.square(errs)))) if errs else None
    return M, mask, rms


def apply_affine(M: np.ndarray, u: float, v: float) -> tuple[float, float]:
    p = M @ np.array([u, v, 1.0], dtype=np.float64)
    return float(p[0]), float(p[1])


def affine_scale_rotation(M: np.ndarray) -> tuple[float, float, float]:
    """
    Retourne (mpp_x, mpp_y, rotation_deg) approx depuis la 2x2.
    """
    a, b = float(M[0, 0]), float(M[0, 1])
    c, d = float(M[1, 0]), float(M[1, 1])
    mpp_x = math.hypot(a, c)
    mpp_y = math.hypot(b, d)
    rot = math.degrees(math.atan2(c, a))
    return mpp_x, mpp_y, rot


def corners_wgs84_from_affine(
    M: np.ndarray,
    width: int,
    height: int,
    epsg: int,
) -> dict:
    """Coins image (0,0)..(w-1,h-1) -> WGS84."""
    pix = {
        "NW": (0.0, 0.0),
        "NE": (float(width - 1), 0.0),
        "SE": (float(width - 1), float(height - 1)),
        "SW": (0.0, float(height - 1)),
    }
    corners_crs = {k: apply_affine(M, u, v) for k, (u, v) in pix.items()}
    corners_ll = {}
    for k, (x, y) in corners_crs.items():
        if epsg == 3857:
            lon, lat = mercator_to_lonlat(x, y)
        else:
            lon, lat = to_wgs84(x, y, epsg)
        corners_ll[k] = {"longitude": lon, "latitude": lat}

    lons = [v["longitude"] for v in corners_ll.values()]
    lats = [v["latitude"] for v in corners_ll.values()]
    return {
        "corners_wgs84": corners_ll,
        "bounds_wgs84": {
            "west": min(lons),
            "east": max(lons),
            "south": min(lats),
            "north": max(lats),
        },
        "maplibre_coordinates": [
            [corners_ll["NW"]["longitude"], corners_ll["NW"]["latitude"]],
            [corners_ll["NE"]["longitude"], corners_ll["NE"]["latitude"]],
            [corners_ll["SE"]["longitude"], corners_ll["SE"]["latitude"]],
            [corners_ll["SW"]["longitude"], corners_ll["SW"]["latitude"]],
        ],
        "corners_crs": {k: {"x": v[0], "y": v[1]} for k, v in corners_crs.items()},
    }


def georeference_image(
    img_bgr: np.ndarray,
    epsg: int,
    min_gcps: int = 3,
    ransac_thresh_m: float = 2.5,
    prefer_margins: bool = True,
) -> GeorefResult:
    """
    Point d'entree : image BGR @ DPI natif + EPSG attendu.
    """
    notes: list[str] = []
    try:
        gcps = extract_gcps_from_image(img_bgr, epsg, prefer_margins=prefer_margins)
    except RuntimeError as exc:
        return GeorefResult(
            ok=False,
            method="vision_unavailable",
            epsg=epsg,
            notes=[str(exc)],
        )

    notes.append(f"gcp_bruts={len(gcps)}")
    if len(gcps) < min_gcps:
        return GeorefResult(
            ok=False,
            method="vision_insufficient_gcps",
            epsg=epsg,
            gcps=gcps,
            notes=notes + [f"Besoin de >= {min_gcps} GCP, obtenu {len(gcps)}"],
        )

    M, mask, rms = fit_affine_ransac(gcps, ransac_thresh_m=ransac_thresh_m)
    if M is None:
        return GeorefResult(
            ok=False,
            method="vision_affine_failed",
            epsg=epsg,
            gcps=gcps,
            notes=notes + ["estimateAffine* a echoue"],
        )

    n_in = sum(1 for m in mask if m)
    if n_in < min_gcps:
        return GeorefResult(
            ok=False,
            method="vision_too_few_inliers",
            epsg=epsg,
            gcps=gcps,
            affine_2x3=M.tolist(),
            inlier_mask=mask,
            rms_m=rms,
            notes=notes + [f"Inliers={n_in} < {min_gcps}"],
        )

    h, w = img_bgr.shape[:2]
    geo = corners_wgs84_from_affine(M, w, h, epsg)
    mpp_x, mpp_y, rot = affine_scale_rotation(M)
    mpp = float(0.5 * (mpp_x + mpp_y))

    return GeorefResult(
        ok=True,
        method="vision_gcp_affine_ransac",
        epsg=epsg,
        gcps=gcps,
        affine_2x3=M.tolist(),
        inlier_mask=mask,
        rms_m=rms,
        meters_per_pixel=mpp,
        rotation_deg=rot,
        bounds_wgs84=geo["bounds_wgs84"],
        corners_wgs84=geo["corners_wgs84"],
        maplibre_coordinates=geo["maplibre_coordinates"],
        notes=notes + [f"inliers={n_in}/{len(gcps)}", f"rms_m={rms}"],
    )


def try_georef_with_fallback(
    img_bgr: np.ndarray,
    epsg: int,
    fallback: Callable[[], dict],
    min_gcps: int = 3,
) -> dict:
    """
    Tente le georef vision ; sinon appelle fallback() qui doit retourner
    un dict avec au minimum bounds_wgs84 (+ meters_per_pixel recommande).
    """
    result = georeference_image(img_bgr, epsg, min_gcps=min_gcps)
    if result.ok:
        return result.to_meta()

    fb = fallback()
    meta = {
        "georef_method": fb.get("georef_method", "cartouche_fallback"),
        "georef_ok": True,
        "georef_fallback": True,
        "georef_vision_attempt": result.to_meta(),
        **{k: v for k, v in fb.items() if k not in ("georef_vision_attempt",)},
    }
    # Preserve notes
    notes = list(result.notes) + list(fb.get("georef_notes") or [])
    meta["georef_notes"] = notes
    return meta


# Helpers export pour assemble_multi
def layer_corners_for_warp(meta: dict) -> dict[str, tuple[float, float]] | None:
    """
    Preferer les coins reels (maplibre / corners_wgs84) a la bbox axis-aligned.
    Retourne {"NW": (lon,lat), ...} ou None.
    """
    ml = meta.get("maplibre_coordinates")
    if isinstance(ml, list) and len(ml) == 4:
        labels = ("NW", "NE", "SE", "SW")
        return {lab: (float(ml[i][0]), float(ml[i][1])) for i, lab in enumerate(labels)}

    corners = meta.get("corners_wgs84")
    if isinstance(corners, dict) and all(k in corners for k in ("NW", "NE", "SE", "SW")):
        out = {}
        for k in ("NW", "NE", "SE", "SW"):
            c = corners[k]
            if "longitude" in c:
                out[k] = (float(c["longitude"]), float(c["latitude"]))
            else:
                out[k] = (float(c[0]), float(c[1]))
        return out
    return None
