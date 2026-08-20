#!/usr/bin/env python3
"""
Superposition multi-reseaux : Eau Bordeaux sur synthese Enedis.

Calage affine (priorite) :
1) Si export/eau_calibration_points.json existe → GCP manuels (calibrate_eau.py)
2) Sinon detection auto des mires PR + projection WGS84 sur canevas Enedis
3) Extraction du calque reseau Eau (fond transparent) + warpAffine + Alpha over
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from itertools import combinations, permutations
from pathlib import Path

import cv2
import numpy as np
from pyproj import Transformer

from assemble_dict_plans import (
    feather_alpha,
    imread_unicode,
    imwrite_unicode,
    inset_alpha_border,
    lonlat_to_mercator,
    make_background_transparent,
)

LABELS = ("PR1", "PR2", "PR3")
PAPER_MPP_1_500_150DPI = 500.0 * 0.0254 / 150.0  # ~0.08467 m/px


def load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def convert_3945_to_wgs84(x: float, y: float) -> tuple[float, float]:
    transformer = Transformer.from_crs("EPSG:3945", "EPSG:4326", always_xy=True)
    lon, lat = transformer.transform(float(x), float(y))
    return float(lon), float(lat)


def load_pr_3945(eau_meta: dict) -> dict[str, tuple[float, float]]:
    raw = eau_meta.get("points_reference_epsg3945") or {}
    if not all(k in raw for k in LABELS):
        raise KeyError("points_reference_epsg3945 manquant dans eau_plan.json")
    return {k: (float(raw[k]["x"]), float(raw[k]["y"])) for k in LABELS}


def canvas_origin_from_enedis(meta: dict) -> tuple[float, float, float]:
    b = meta["bounds_wgs84"]
    mpp = float(meta["meters_per_pixel"])
    min_x, _ = lonlat_to_mercator(b["west"], b["south"])
    _, max_y = lonlat_to_mercator(b["east"], b["north"])
    return min_x, max_y, mpp


def wgs84_to_canvas_px(
    lon: float,
    lat: float,
    min_x: float,
    max_y: float,
    mpp: float,
) -> tuple[float, float]:
    mx, my = lonlat_to_mercator(lon, lat)
    return (mx - min_x) / mpp, (max_y - my) / mpp


def ensure_bgra(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    if img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    return img.copy()


def prepare_enedis_base(enedis_img: np.ndarray) -> np.ndarray:
    if enedis_img.ndim == 2:
        base = make_background_transparent(cv2.cvtColor(enedis_img, cv2.COLOR_GRAY2BGR))
    elif enedis_img.shape[2] == 3:
        base = make_background_transparent(enedis_img)
        a = base[:, :, 3].astype(np.float32)
        base[:, :, 3] = np.clip(np.maximum(a, 180), 0, 255).astype(np.uint8)
    else:
        base = ensure_bgra(enedis_img)
    return base


def finalize_canvas(canvas: np.ndarray) -> np.ndarray:
    rgb = canvas[:, :, :3].copy()
    a = canvas[:, :, 3]
    rgb[a == 0] = 255
    final = canvas.copy()
    final[:, :, :3] = rgb
    final[:, :, 3] = np.where(a > 0, np.maximum(a, 200), 0).astype(np.uint8)
    return final


def warp_layer_by_bounds(
    layer_bgra: np.ndarray,
    bounds: dict,
    min_x: float,
    max_y: float,
    mpp: float,
    canvas_w: int,
    canvas_h: int,
    corners_ll: dict[str, tuple[float, float]] | None = None,
) -> np.ndarray:
    """
    Projette un calque sur le canevas Enedis.
    Preferer corners_ll (NW/NE/SE/SW en lon/lat) issus des GCP ;
    sinon bbox axis-aligned bounds_wgs84.
    """
    h, w = layer_bgra.shape[:2]
    if corners_ll and all(k in corners_ll for k in ("NW", "NE", "SE", "SW")):
        corners = corners_ll
    else:
        corners = {
            "NW": (float(bounds["west"]), float(bounds["north"])),
            "NE": (float(bounds["east"]), float(bounds["north"])),
            "SE": (float(bounds["east"]), float(bounds["south"])),
            "SW": (float(bounds["west"]), float(bounds["south"])),
        }
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    dst = np.float32(
        [
            wgs84_to_canvas_px(*corners["NW"], min_x, max_y, mpp),
            wgs84_to_canvas_px(*corners["NE"], min_x, max_y, mpp),
            wgs84_to_canvas_px(*corners["SE"], min_x, max_y, mpp),
            wgs84_to_canvas_px(*corners["SW"], min_x, max_y, mpp),
        ]
    )
    H = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(
        layer_bgra,
        H,
        (canvas_w, canvas_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    a = warped[:, :, 3]
    warped[:, :, 3] = np.where(a >= 128, np.uint8(255), np.uint8(0))
    return warped


def overlay_bounds_layer_on_canvas(
    canvas: np.ndarray,
    layer_img: np.ndarray,
    layer_meta: dict,
    enedis_meta: dict,
    label: str = "calque",
    feather: int = 10,
    inset: int = 3,
    lum_thr: int = 210,
    sat_boost: float = 1.30,
) -> np.ndarray:
    """
    Superpose un calque dont l'emprise est dans bounds_wgs84 (Alpha over).
    Utilise les coins GCP (maplibre_coordinates) s'ils sont disponibles.
    """
    min_x, max_y, mpp = canvas_origin_from_enedis(enedis_meta)
    canvas_h, canvas_w = canvas.shape[:2]
    bounds = layer_meta.get("bounds_wgs84")
    if not bounds:
        raise KeyError(f"{label} : bounds_wgs84 manquant")

    if layer_img.ndim == 2:
        layer_img = cv2.cvtColor(layer_img, cv2.COLOR_GRAY2BGRA)
    elif layer_img.shape[2] == 3:
        layer_img = cv2.cvtColor(layer_img, cv2.COLOR_BGR2BGRA)

    if int(np.count_nonzero(layer_img[:, :, 3])) > 0:
        layer = layer_img.copy()
    else:
        bgr = cv2.cvtColor(layer_img, cv2.COLOR_BGRA2BGR)
        layer = extract_eau_network_layer(bgr, lum_thr=lum_thr, sat_boost=sat_boost)

    layer = inset_alpha_border(layer, inset=inset)
    if feather > 0:
        layer = feather_alpha(layer, width=feather)

    try:
        from georef_vision import layer_corners_for_warp

        corners_ll = layer_corners_for_warp(layer_meta)
    except Exception:
        corners_ll = None

    warped = warp_layer_by_bounds(
        layer,
        bounds,
        min_x,
        max_y,
        mpp,
        canvas_w,
        canvas_h,
        corners_ll=corners_ll,
    )
    alpha_over_composite(canvas, warped)
    mode = "gcp_corners" if corners_ll else "axis_bounds"
    print(
        f"  {label} overlay OK [{mode}] "
        f"({bounds['west']:.6f},{bounds['south']:.6f}"
        f" -> {bounds['east']:.6f},{bounds['north']:.6f})",
        flush=True,
    )
    return warped


def overlay_orange_on_canvas(
    canvas: np.ndarray,
    orange_img: np.ndarray,
    orange_meta: dict,
    enedis_meta: dict,
    feather: int = 10,
    inset: int = 3,
    lum_thr: int = 210,
    sat_boost: float = 1.30,
) -> np.ndarray:
    """Superpose le plan Orange (emprise WGS84) en Alpha over."""
    return overlay_bounds_layer_on_canvas(
        canvas,
        orange_img,
        orange_meta,
        enedis_meta,
        label="Orange",
        feather=feather,
        inset=inset,
        lum_thr=lum_thr,
        sat_boost=sat_boost,
    )


def overlay_sdeeg_on_canvas(
    canvas: np.ndarray,
    sdeeg_img: np.ndarray,
    sdeeg_meta: dict,
    enedis_meta: dict,
    feather: int = 10,
    inset: int = 3,
    lum_thr: int = 210,
    sat_boost: float = 1.30,
) -> np.ndarray:
    """Superpose le plan SDEEG eclairage public (emprise WGS84) en Alpha over."""
    return overlay_bounds_layer_on_canvas(
        canvas,
        sdeeg_img,
        sdeeg_meta,
        enedis_meta,
        label="SDEEG",
        feather=feather,
        inset=inset,
        lum_thr=lum_thr,
        sat_boost=sat_boost,
    )


def _synthetic_mire(size: int = 45, radius: int = 16, cross: int = 13) -> np.ndarray:
    t = np.full((size, size), 255, np.uint8)
    c = size // 2
    cv2.circle(t, (c, c), radius, 0, 2)
    cv2.line(t, (c, c - cross), (c, c + cross), 0, 2)
    cv2.line(t, (c - cross, c), (c + cross, c), 0, 2)
    cv2.circle(t, (c, c), 2, 0, -1)
    return t


def _synthetic_cross(size: int = 31, arm: int = 10) -> np.ndarray:
    t = np.full((size, size), 255, np.uint8)
    c = size // 2
    cv2.line(t, (c, c - arm), (c, c + arm), 0, 2)
    cv2.line(t, (c - arm, c), (c + arm, c), 0, 2)
    return t


def _dark_fraction(gray: np.ndarray, x: float, y: float, r: int = 16) -> float:
    h, w = gray.shape
    x0, y0 = max(0, int(x) - r), max(0, int(y) - r)
    x1, y1 = min(w, int(x) + r), min(h, int(y) + r)
    patch = gray[y0:y1, x0:x1]
    if patch.size == 0:
        return 0.0
    return float((patch < 50).mean())


def _nms_peaks(
    response: np.ndarray,
    thr: float,
    templ_w: int,
    templ_h: int,
    ox: int,
    oy: int,
    min_dist: float = 55.0,
    max_n: int = 80,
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
        x = float(xs[idx] + templ_w / 2 + ox)
        y = float(ys[idx] + templ_h / 2 + oy)
        sc = float(scores[idx])
        if any((x - kx) ** 2 + (y - ky) ** 2 < min_dist**2 for kx, ky, _ in kept):
            continue
        kept.append((x, y, sc))
    return kept


def _geo_offset_px(
    prs_3945: dict[str, tuple[float, float]],
    from_pr: str,
    to_pr: str,
    rot: str,
    mpp: float,
) -> tuple[float, float]:
    """Offset image (x right, y down) from geo delta, for a map orientation."""
    e = (prs_3945[to_pr][0] - prs_3945[from_pr][0]) / mpp
    n = (prs_3945[to_pr][1] - prs_3945[from_pr][1]) / mpp
    x, y = e, -n  # north-up
    if rot == "north_up":
        return x, y
    if rot in ("south_up", "rot180"):
        return -x, -y
    if rot == "rot90cw":
        return y, -x
    if rot == "rot90ccw":
        return -y, x
    raise ValueError(rot)


def _local_refine(
    gray: np.ndarray,
    ex: float,
    ey: float,
    templates: list[np.ndarray],
    rad: int = 260,
) -> tuple[float, float, float] | None:
    """
    Affine locale autour de (ex, ey). Score = match * proximite au predict geo
    pour eviter un faux positif eloigne dans la fenetre de recherche.
    """
    h, w = gray.shape
    best: tuple[float, float, float] | None = None
    x0, y0 = max(0, int(ex - rad)), max(0, int(ey - rad))
    x1, y1 = min(w, int(ex + rad)), min(h, int(ey + rad))
    roi = gray[y0:y1, x0:x1]

    def consider(px: float, py: float, raw: float) -> None:
        nonlocal best
        dist = math.hypot(px - ex, py - ey)
        # Penalise les pics loin du predict 3945 (fenetre large = pieges)
        score = float(raw) * math.exp(-dist / 90.0)
        if best is None or score > best[2]:
            best = (px, py, score)

    for templ in templates:
        s = templ.shape[0]
        if roi.shape[0] < s or roi.shape[1] < s:
            continue
        res = cv2.matchTemplate(roi, templ, cv2.TM_CCOEFF_NORMED)
        # Top-3 locaux plutot qu'un seul max global
        flat = res.reshape(-1)
        if flat.size == 0:
            continue
        n = min(5, flat.size)
        idxs = np.argpartition(-flat, n - 1)[:n]
        for idx in idxs:
            iy, ix = divmod(int(idx), res.shape[1])
            px = ix + s / 2 + x0
            py = iy + s / 2 + y0
            consider(px, py, float(res[iy, ix]))

    blur = cv2.GaussianBlur(roi, (5, 5), 0)
    circles = cv2.HoughCircles(
        blur,
        cv2.HOUGH_GRADIENT,
        1.2,
        18,
        param1=90,
        param2=16,
        minRadius=7,
        maxRadius=30,
    )
    if circles is not None:
        for circ in circles[0]:
            px, py = float(circ[0] + x0), float(circ[1] + y0)
            consider(px, py, 0.45)

    return best


def detect_pr_pixels(
    eau_img: np.ndarray,
    prs_3945: dict[str, tuple[float, float]],
    paper_mpp: float = PAPER_MPP_1_500_150DPI,
) -> tuple[dict[str, tuple[float, float]], dict]:
    """
    Localise PR1/PR2/PR3 en pixels sur l'image Eau.
    Strategie : mires (cercle+croix / croix) + triangle geodesique EPSG:3945.
    """
    gray = cv2.cvtColor(eau_img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    y0, y1 = 120, int(h * 0.92)
    x0, x1 = 120, w - 20
    roi = gray[y0:y1, x0:x1]

    mire = _synthetic_mire()
    cross = _synthetic_cross()
    res = cv2.matchTemplate(roi, mire, cv2.TM_CCOEFF_NORMED)
    peaks = _nms_peaks(res, thr=0.32, templ_w=mire.shape[1], templ_h=mire.shape[0], ox=x0, oy=y0)

    # Bootstrap un template reel depuis le meilleur pic sombre
    seed = None
    for x, y, sc in peaks:
        if _dark_fraction(gray, x, y) >= 0.04 and sc >= 0.35:
            seed = (x, y, sc)
            break
    if seed is None and peaks:
        seed = peaks[0]

    templates: list[np.ndarray] = [mire, cross]
    if seed is not None:
        s = 45
        half = s // 2
        sx, sy = int(seed[0]), int(seed[1])
        patch = gray[sy - half : sy - half + s, sx - half : sx - half + s]
        if patch.shape == (s, s):
            templates.insert(0, patch.copy())
            # Re-scan avec template reel
            res2 = cv2.matchTemplate(roi, patch, cv2.TM_CCOEFF_NORMED)
            peaks = _nms_peaks(
                res2,
                thr=0.38,
                templ_w=s,
                templ_h=s,
                ox=x0,
                oy=y0,
                max_n=40,
            )

    mire_seeds = [
        (x, y, sc)
        for x, y, sc in peaks
        if _dark_fraction(gray, x, y) >= 0.015 or sc >= 0.85
    ][:12]
    if seed is not None and not any(
        math.hypot(x - seed[0], y - seed[1]) < 5 for x, y, _ in mire_seeds
    ):
        mire_seeds.insert(0, seed)

    td = {
        (a, b): math.hypot(
            prs_3945[a][0] - prs_3945[b][0],
            prs_3945[a][1] - prs_3945[b][1],
        )
        / paper_mpp
        for a, b in combinations(LABELS, 2)
    }

    best: tuple[float, dict[str, tuple[float, float, float]], dict, str, str] | None = None
    rots = ("north_up", "south_up", "rot90cw", "rot90ccw")

    for sx, sy, ssc in mire_seeds:
        for known_lab in LABELS:
            for rot in rots:
                assign: dict[str, tuple[float, float, float]] = {
                    known_lab: (sx, sy, float(ssc))
                }
                ok = True
                for lab in LABELS:
                    if lab == known_lab:
                        continue
                    ox, oy = _geo_offset_px(prs_3945, known_lab, lab, rot, paper_mpp)
                    ex, ey = sx + ox, sy + oy
                    if not (30 < ex < w - 30 and 30 < ey < h - 30):
                        ok = False
                        break
                    hit = _local_refine(gray, ex, ey, templates, rad=220)
                    if hit is None or hit[2] < 0.12:
                        # Fallback : position predite pure (echelle papier 1:500)
                        hit = (ex, ey, 0.10)
                    assign[lab] = hit
                if not ok:
                    continue

                ratios: dict[tuple[str, str], float] = {}
                err = 0.0
                for a, b in combinations(LABELS, 2):
                    d = math.hypot(
                        assign[a][0] - assign[b][0],
                        assign[a][1] - assign[b][1],
                    )
                    r = d / td[(a, b)]
                    if not (0.90 <= r <= 1.10):
                        ok = False
                        break
                    ratios[(a, b)] = r
                    err += (r - 1.0) ** 2
                if not ok:
                    continue

                score = err - 0.01 * sum(assign[k][2] for k in LABELS)
                if best is None or score < best[0]:
                    best = (score, assign, ratios, known_lab, rot)

    # Fallback : trio global parmi pics + permutation des labels
    if best is None:
        cands = mire_seeds[:25] or peaks[:40]
        for i, j, k in combinations(range(len(cands)), 3):
            trio = [cands[i], cands[j], cands[k]]
            for perm in permutations(LABELS):
                assign = {perm[t]: (*trio[t][:2], float(trio[t][2])) for t in range(3)}
                ratios = {}
                ok = True
                err = 0.0
                for a, b in combinations(LABELS, 2):
                    d = math.hypot(
                        assign[a][0] - assign[b][0],
                        assign[a][1] - assign[b][1],
                    )
                    r = d / td[(a, b)]
                    if not (0.85 <= r <= 1.15):
                        ok = False
                        break
                    ratios[(a, b)] = r
                    err += (r - 1.0) ** 2
                if not ok:
                    continue
                score = err - 0.01 * sum(assign[lab][2] for lab in LABELS)
                if best is None or score < best[0]:
                    best = (score, assign, ratios, "global", "perm")

    if best is None:
        raise RuntimeError(
            "Impossible de detecter les 3 mires PR sur eau_plan.png "
            "(matchTemplate + geometrie 3945)."
        )

    _, assign, ratios, known_lab, rot = best
    pixels = {k: (float(v[0]), float(v[1])) for k, v in assign.items()}
    info = {
        "method": "matchTemplate_gcp_geo",
        "paper_meters_per_pixel": paper_mpp,
        "seed_label": known_lab,
        "orientation": rot,
        "scores": {k: float(v[2]) for k, v in assign.items()},
        "distance_ratios": {
            f"{a}_{b}": float(ratios[(a, b)]) for a, b in combinations(LABELS, 2)
        },
        "pr_pixels": {k: {"x": pixels[k][0], "y": pixels[k][1]} for k in LABELS},
    }
    return pixels, info


def load_manual_calibration(path: Path) -> tuple[np.ndarray, dict]:
    """
    Charge eau_calibration_points.json → matrice affine 2x3 (Eau → Enedis).
    """
    data = load_json(path)
    points = data.get("points") or []
    if len(points) < 3:
        raise ValueError(f"Calibration incomplete dans {path.name} (besoin de 3 points)")

    eau_pts = []
    enedis_pts = []
    for p in points[:3]:
        eau_pts.append((float(p["eau"]["x"]), float(p["eau"]["y"])))
        enedis_pts.append((float(p["enedis"]["x"]), float(p["enedis"]["y"])))

    if data.get("affine_2x3"):
        M = np.asarray(data["affine_2x3"], dtype=np.float64)
        if M.shape != (2, 3):
            raise ValueError("affine_2x3 invalide (attendu 2x3)")
    else:
        M = cv2.getAffineTransform(np.float32(eau_pts), np.float32(enedis_pts))

    info = {
        "source": str(path),
        "points": points[:3],
        "eau_pixels": [{"x": x, "y": y} for x, y in eau_pts],
        "enedis_pixels": [{"x": x, "y": y} for x, y in enedis_pts],
    }
    return M, info


def extract_eau_network_layer(
    img_bgr: np.ndarray,
    lum_thr: int = 210,
    sat_keep: float = 0.10,
    sat_boost: float = 1.35,
) -> np.ndarray:
    """
    Isole les traces utiles du plan Eau (reseaux / textes) :
    - fond gris/blanc (luminance > lum_thr, faible saturation) → Alpha 0
    - traits colores / noirs → Alpha 255
    - dilatation 2x2 du masque + leger boost de saturation
    """
    if img_bgr.ndim == 2:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    elif img_bgr.shape[2] == 4:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_BGRA2BGR)

    b = img_bgr[:, :, 0].astype(np.float32)
    g = img_bgr[:, :, 1].astype(np.float32)
    r = img_bgr[:, :, 2].astype(np.float32)
    lum = 0.114 * b + 0.587 * g + 0.299 * r
    mx = np.maximum(np.maximum(b, g), r)
    mn = np.minimum(np.minimum(b, g), r)
    sat = np.divide(mx - mn, mx, out=np.zeros_like(mx), where=mx > 1.0)

    # Encre = sombre OU colore (bleu/vert/marron/noir) ; fond clair desature → transparent
    is_background = (lum > float(lum_thr)) & (sat < sat_keep)
    is_ink = ~is_background
    alpha = np.where(is_ink, np.uint8(255), np.uint8(0))

    # Dilatation legere pour conserver les canalisations fines apres warp
    kernel = np.ones((2, 2), np.uint8)
    alpha = cv2.dilate(alpha, kernel, iterations=1)

    # Boost saturation sur le calque (traits plus lisibles)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * float(sat_boost), 0, 255)
    boosted = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    out = cv2.cvtColor(boosted, cv2.COLOR_BGR2BGRA)
    out[:, :, 3] = alpha
    # RGB inutiles sous alpha 0 (proprete / compression)
    out[alpha == 0, :3] = 0
    return out


def alpha_over_composite(dst: np.ndarray, src: np.ndarray) -> None:
    """Compose src (BGRA) par-dessus dst (BGRA) via le canal Alpha (Porter-Duff over)."""
    mask = src[:, :, 3] > 0
    if not np.any(mask):
        return
    ys, xs = np.where(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1

    s = src[y0:y1, x0:x1].astype(np.float32)
    d = dst[y0:y1, x0:x1].astype(np.float32)
    sa = s[:, :, 3:4] / 255.0
    da = d[:, :, 3:4] / 255.0

    out_a = sa + da * (1.0 - sa)
    out_rgb = s[:, :, :3] * sa + d[:, :, :3] * da * (1.0 - sa)
    out_rgb = np.where(out_a > 1e-6, out_rgb / np.maximum(out_a, 1e-6), 0.0)

    out = dst[y0:y1, x0:x1]
    out[:, :, :3] = np.clip(out_rgb, 0, 255).astype(np.uint8)
    out[:, :, 3] = np.clip(out_a[:, :, 0] * 255.0, 0, 255).astype(np.uint8)


def warp_and_blend(
    enedis_img: np.ndarray,
    eau_img: np.ndarray,
    M: np.ndarray,
    feather: int = 20,
    inset: int = 5,
    lum_thr: int = 210,
    sat_boost: float = 1.35,
    base_canvas: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Superpose Eau via affine M.
    Si base_canvas est fourni, compose dessus ; sinon cree la base Enedis.
    Retourne (canvas BGRA, calque Eau warpe BGRA).
    """
    canvas_h, canvas_w = (
        base_canvas.shape[:2] if base_canvas is not None else enedis_img.shape[:2]
    )

    print(
        f"  Extraction calque Eau (lum_thr={lum_thr}, dilate 2x2, sat_boost={sat_boost})",
        flush=True,
    )
    eau_bgra = extract_eau_network_layer(
        eau_img, lum_thr=lum_thr, sat_boost=sat_boost
    )
    ink_px = int(np.count_nonzero(eau_bgra[:, :, 3]))
    print(f"  Pixels reseau Eau : {ink_px}", flush=True)

    eau_bgra = inset_alpha_border(eau_bgra, inset=inset)
    if feather > 0:
        eau_bgra = feather_alpha(eau_bgra, width=feather)

    warped = cv2.warpAffine(
        eau_bgra,
        M,
        (canvas_w, canvas_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    a = warped[:, :, 3]
    warped[:, :, 3] = np.where(a >= 128, np.uint8(255), np.uint8(0))
    print("  warpAffine Eau OK", flush=True)

    canvas = base_canvas.copy() if base_canvas is not None else prepare_enedis_base(enedis_img)
    alpha_over_composite(canvas, warped)
    print("  Alpha over Eau OK", flush=True)
    return canvas, warped


def assemble_multi(
    enedis_img: np.ndarray,
    enedis_meta: dict,
    eau_img: np.ndarray | None = None,
    eau_meta: dict | None = None,
    orange_img: np.ndarray | None = None,
    orange_meta: dict | None = None,
    sdeeg_img: np.ndarray | None = None,
    sdeeg_meta: dict | None = None,
    feather: int = 20,
    inset: int = 5,
    calibration_path: Path | None = None,
    lum_thr: int = 210,
    sat_boost: float = 1.35,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict]:
    """
    Assemble Enedis + calques optionnels (Eau, Orange, SDEEG).
    Retourne (synthese, overlays{'eau'|'orange'|'sdeeg'}, meta).
    """
    if eau_img is None and orange_img is None and sdeeg_img is None:
        raise ValueError("Aucun calque secondaire (Eau / Orange / SDEEG) a superposer")

    canvas_h, canvas_w = enedis_img.shape[:2]
    min_x, max_y, mpp = canvas_origin_from_enedis(enedis_meta)
    canvas = prepare_enedis_base(enedis_img)
    overlays: dict[str, np.ndarray] = {}
    layer_names = ["enedis_assemble"]

    manual_info = None
    detect_info = None
    pr_pix = None
    dst_pts = None
    prs_3945 = None
    prs_wgs84 = None
    transform_model = "enedis_base"
    M = None

    if eau_img is not None and eau_meta is not None:
        if calibration_path is not None and calibration_path.is_file():
            print(f"  Calibration manuelle Eau : {calibration_path.name}", flush=True)
            M, manual_info = load_manual_calibration(calibration_path)
            transform_model = "getAffineTransform_manual_gcp"
            for i, (e, a) in enumerate(
                zip(manual_info["enedis_pixels"], manual_info["eau_pixels"]), start=1
            ):
                print(
                    f"    P{i}: Eau=({a['x']:.1f},{a['y']:.1f}) -> "
                    f"Enedis=({e['x']:.1f},{e['y']:.1f})",
                    flush=True,
                )
            print("  getAffineTransform (manuel) OK", flush=True)
        else:
            prs_3945 = load_pr_3945(eau_meta)
            print("  PR EPSG:3945 :", {k: prs_3945[k] for k in LABELS}, flush=True)

            pr_pix, detect_info = detect_pr_pixels(eau_img, prs_3945)
            print(
                "  PR pixels Eau detectes :",
                {k: (round(pr_pix[k][0], 1), round(pr_pix[k][1], 1)) for k in LABELS},
                flush=True,
            )
            print(
                f"  Detection : seed={detect_info['seed_label']} "
                f"orient={detect_info['orientation']} "
                f"ratios={detect_info['distance_ratios']}",
                flush=True,
            )

            prs_wgs84 = {k: convert_3945_to_wgs84(*prs_3945[k]) for k in LABELS}
            dst_pts = {
                k: wgs84_to_canvas_px(*prs_wgs84[k], min_x, max_y, mpp) for k in LABELS
            }
            print(
                "  PR pixels canevas Enedis :",
                {k: (round(dst_pts[k][0], 1), round(dst_pts[k][1], 1)) for k in LABELS},
                flush=True,
            )

            src = np.float32([pr_pix[k] for k in LABELS])
            dst = np.float32([dst_pts[k] for k in LABELS])
            M = cv2.getAffineTransform(src, dst)
            transform_model = "getAffineTransform_pr_gcp"
            print("  getAffineTransform OK", flush=True)

        canvas, eau_warped = warp_and_blend(
            enedis_img,
            eau_img,
            M,
            feather=feather,
            inset=inset,
            lum_thr=lum_thr,
            sat_boost=sat_boost,
            base_canvas=canvas,
        )
        overlays["eau"] = eau_warped
        layer_names.append("eau_bordeaux_network")

    if orange_img is not None and orange_meta is not None:
        print("  Superposition Orange (emprise WGS84)...", flush=True)
        orange_warped = overlay_orange_on_canvas(
            canvas,
            orange_img,
            orange_meta,
            enedis_meta,
            feather=max(8, feather // 2),
            inset=max(2, inset // 2),
            lum_thr=lum_thr,
            sat_boost=sat_boost,
        )
        overlays["orange"] = orange_warped
        layer_names.append("orange_network")
        if transform_model == "enedis_base":
            transform_model = "orange_bounds_perspective"
        else:
            transform_model = f"{transform_model}+orange_bounds"

    if sdeeg_img is not None and sdeeg_meta is not None:
        print("  Superposition SDEEG eclairage public (emprise WGS84)...", flush=True)
        sdeeg_warped = overlay_sdeeg_on_canvas(
            canvas,
            sdeeg_img,
            sdeeg_meta,
            enedis_meta,
            feather=max(8, feather // 2),
            inset=max(2, inset // 2),
            lum_thr=lum_thr,
            sat_boost=sat_boost,
        )
        overlays["sdeeg"] = sdeeg_warped
        layer_names.append("sdeeg_eclairage_public")
        if transform_model == "enedis_base":
            transform_model = "sdeeg_bounds_perspective"
        else:
            transform_model = f"{transform_model}+sdeeg_bounds"

    final = finalize_canvas(canvas)

    meta: dict = {
        "crs": "EPSG:4326",
        "projected_crs": enedis_meta.get("projected_crs", "EPSG:3857"),
        "meters_per_pixel": mpp,
        "canvas_size_px": {"width": canvas_w, "height": canvas_h},
        "bounds_wgs84": enedis_meta.get("bounds_wgs84"),
        "maplibre_coordinates": enedis_meta.get("maplibre_coordinates"),
        "transform_model": transform_model,
        "layers": layer_names,
        "blend": "alpha_over",
        "eau_extract": {
            "lum_thr": lum_thr,
            "sat_boost": sat_boost,
            "dilate_kernel": [2, 2],
        },
    }
    if M is not None:
        meta["affine_2x3"] = M.tolist()
    if "eau" in overlays:
        meta["eau_overlay_png"] = "eau_reseau_georef.png"
    if "orange" in overlays:
        meta["orange_overlay_png"] = "orange_reseau_georef.png"
        meta["orange_bounds_wgs84"] = orange_meta.get("bounds_wgs84")
        meta["orange_center_wgs84"] = orange_meta.get("center_wgs84")
        meta["orange_georef_method"] = orange_meta.get("georef_method")
        meta["orange_georef_rms_m"] = orange_meta.get("georef_rms_m")
        if orange_meta.get("gcps"):
            meta["orange_gcp_count"] = len(orange_meta["gcps"])
    if "sdeeg" in overlays:
        meta["sdeeg_overlay_png"] = "sdeeg_reseau_georef.png"
        meta["sdeeg_bounds_wgs84"] = sdeeg_meta.get("bounds_wgs84")
        meta["sdeeg_georef_method"] = sdeeg_meta.get("georef_method")
        meta["sdeeg_georef_rms_m"] = sdeeg_meta.get("georef_rms_m")
        if sdeeg_meta.get("gcps"):
            meta["sdeeg_gcp_count"] = len(sdeeg_meta["gcps"])
    if eau_meta is not None:
        meta["eau_georef_method"] = eau_meta.get("georef_method")
        meta["eau_georef_rms_m"] = eau_meta.get("georef_rms_m")
        meta["eau_crs_detection"] = eau_meta.get("crs_detection")
    if manual_info is not None:
        meta["manual_calibration"] = manual_info
    if detect_info is not None and pr_pix is not None and dst_pts is not None:
        meta["eau_pr_detection"] = detect_info
        meta["pr_pixels_eau"] = {
            k: {"x": pr_pix[k][0], "y": pr_pix[k][1]} for k in LABELS
        }
        meta["pr_pixels_enedis_canvas"] = {
            k: {"x": float(dst_pts[k][0]), "y": float(dst_pts[k][1])} for k in LABELS
        }
    if prs_3945 is not None and prs_wgs84 is not None:
        meta["points_reference_epsg3945"] = {
            k: {"x": prs_3945[k][0], "y": prs_3945[k][1]} for k in LABELS
        }
        meta["points_reference_eau"] = {
            k: {"longitude": prs_wgs84[k][0], "latitude": prs_wgs84[k][1]}
            for k in LABELS
        }
    return final, overlays, meta


def main(argv=None) -> int:
    root = Path(__file__).resolve().parent.parent
    export = root / "export"
    parser = argparse.ArgumentParser(
        description="Superpose Eau / Orange / SDEEG (calques Alpha) sur Enedis."
    )
    parser.add_argument("-i", "--input", type=Path, default=export)
    parser.add_argument("-o", "--output", type=Path, default=None)
    parser.add_argument("--feather", type=int, default=20)
    parser.add_argument("--inset", type=int, default=5)
    parser.add_argument(
        "--lum-thr",
        type=int,
        default=210,
        help="Seuil luminance fond (pixels plus clairs → transparents)",
    )
    parser.add_argument(
        "--sat-boost",
        type=float,
        default=1.35,
        help="Facteur de saturation des calques reseau",
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        default=None,
        help="JSON GCP manuels Eau (defaut: <input>/eau_calibration_points.json si present)",
    )
    parser.add_argument(
        "--auto-pr",
        action="store_true",
        help="Ignore la calibration manuelle Eau et force la detection PR auto",
    )
    args = parser.parse_args(argv)

    in_dir = args.input.resolve()
    out_dir = (args.output or in_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    enedis_png = in_dir / "plan_de_synthese_assemble.png"
    enedis_json = in_dir / "plan_de_synthese_assemble.json"
    eau_png = in_dir / "eau_plan.png"
    eau_json = in_dir / "eau_plan.json"
    orange_png = in_dir / "orange_plan.png"
    orange_json = in_dir / "orange_plan.json"
    sdeeg_png = in_dir / "sdeeg_plan.png"
    sdeeg_json = in_dir / "sdeeg_plan.json"
    calib_json = (
        None
        if args.auto_pr
        else (args.calibration or (in_dir / "eau_calibration_points.json"))
    )

    for p in (enedis_png, enedis_json):
        if not p.is_file():
            print(f"Fichier manquant : {p}", file=sys.stderr)
            return 1

    has_eau = eau_png.is_file() and eau_json.is_file()
    has_orange = orange_png.is_file() and orange_json.is_file()
    has_sdeeg = sdeeg_png.is_file() and sdeeg_json.is_file()
    if not has_eau and not has_orange and not has_sdeeg:
        print(
            "Aucun calque Eau/Orange/SDEEG (eau_plan.* / orange_plan.* / sdeeg_plan.*).",
            file=sys.stderr,
        )
        return 1

    print("--- Assemblage multi-reseaux (Alpha) ---", flush=True)
    enedis_meta = load_json(enedis_json)
    enedis_img = imread_unicode(enedis_png, cv2.IMREAD_UNCHANGED)
    if enedis_img is None:
        print("Lecture Enedis impossible.", file=sys.stderr)
        return 1
    if enedis_img.ndim == 2:
        enedis_img = cv2.cvtColor(enedis_img, cv2.COLOR_GRAY2BGR)
    elif enedis_img.shape[2] == 4:
        enedis_img = cv2.cvtColor(enedis_img, cv2.COLOR_BGRA2BGR)

    print(f"  Enedis : {enedis_img.shape[1]}x{enedis_img.shape[0]}", flush=True)

    eau_img = None
    eau_meta = None
    if has_eau:
        eau_meta = load_json(eau_json)
        eau_img = imread_unicode(eau_png, cv2.IMREAD_UNCHANGED)
        if eau_img is None:
            print("Lecture Eau impossible.", file=sys.stderr)
            return 1
        if eau_img.ndim == 2:
            eau_img = cv2.cvtColor(eau_img, cv2.COLOR_GRAY2BGR)
        elif eau_img.shape[2] == 4:
            # conserve alpha si present, sinon BGR
            pass
        print(f"  Eau    : {eau_img.shape[1]}x{eau_img.shape[0]}", flush=True)
        if calib_json is not None and Path(calib_json).is_file():
            print(f"  Mode Eau : calibration manuelle ({Path(calib_json).name})", flush=True)
        else:
            print("  Mode Eau : detection PR automatique", flush=True)

    orange_img = None
    orange_meta = None
    if has_orange:
        orange_meta = load_json(orange_json)
        orange_img = imread_unicode(orange_png, cv2.IMREAD_UNCHANGED)
        if orange_img is None:
            print("Lecture Orange impossible.", file=sys.stderr)
            return 1
        print(
            f"  Orange : {orange_img.shape[1]}x{orange_img.shape[0]}",
            flush=True,
        )

    sdeeg_img = None
    sdeeg_meta = None
    if has_sdeeg:
        sdeeg_meta = load_json(sdeeg_json)
        sdeeg_img = imread_unicode(sdeeg_png, cv2.IMREAD_UNCHANGED)
        if sdeeg_img is None:
            print("Lecture SDEEG impossible.", file=sys.stderr)
            return 1
        print(
            f"  SDEEG  : {sdeeg_img.shape[1]}x{sdeeg_img.shape[0]}",
            flush=True,
        )

    try:
        final, overlays, meta = assemble_multi(
            enedis_img,
            enedis_meta,
            eau_img=eau_img,
            eau_meta=eau_meta,
            orange_img=orange_img,
            orange_meta=orange_meta,
            sdeeg_img=sdeeg_img,
            sdeeg_meta=sdeeg_meta,
            feather=args.feather,
            inset=args.inset,
            calibration_path=Path(calib_json) if (has_eau and calib_json) else None,
            lum_thr=args.lum_thr,
            sat_boost=args.sat_boost,
        )
    except Exception as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 1

    # Persiste les pixels PR detectes (mode auto uniquement)
    if has_eau and eau_meta is not None:
        if meta.get("pr_pixels_eau") and meta.get("eau_pr_detection"):
            eau_meta["pr_pixels"] = meta["pr_pixels_eau"]
            eau_meta["pr_pixels_info"] = {
                **(eau_meta.get("pr_pixels_info") or {}),
                "detection": meta["eau_pr_detection"],
            }
            eau_json.write_text(
                json.dumps(eau_meta, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    out_png = out_dir / "plan_de_synthese_MULTI_RESEAUX.png"
    out_json = out_dir / "plan_de_synthese_MULTI_RESEAUX.json"
    if not imwrite_unicode(out_png, final):
        print(f"Echec ecriture {out_png}", file=sys.stderr)
        return 1

    if "eau" in overlays:
        eau_overlay_png = out_dir / "eau_reseau_georef.png"
        if not imwrite_unicode(eau_overlay_png, overlays["eau"]):
            print(f"Echec ecriture {eau_overlay_png}", file=sys.stderr)
            return 1
        eau_overlay_meta = {
            "crs": "EPSG:4326",
            "operator": "eau_bordeaux",
            "bounds_wgs84": meta.get("bounds_wgs84"),
            "maplibre_coordinates": meta.get("maplibre_coordinates"),
            "canvas_size_px": meta.get("canvas_size_px"),
            "meters_per_pixel": meta.get("meters_per_pixel"),
            "source_png": eau_overlay_png.name,
        }
        (out_dir / "eau_reseau_georef.json").write_text(
            json.dumps(eau_overlay_meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"  Eau  : {eau_overlay_png}", flush=True)

    if "orange" in overlays:
        orange_overlay_png = out_dir / "orange_reseau_georef.png"
        if not imwrite_unicode(orange_overlay_png, overlays["orange"]):
            print(f"Echec ecriture {orange_overlay_png}", file=sys.stderr)
            return 1
        orange_overlay_meta = {
            "crs": "EPSG:4326",
            "operator": "orange",
            "bounds_wgs84": meta.get("bounds_wgs84"),
            "maplibre_coordinates": meta.get("maplibre_coordinates"),
            "canvas_size_px": meta.get("canvas_size_px"),
            "meters_per_pixel": meta.get("meters_per_pixel"),
            "source_png": orange_overlay_png.name,
            "native_bounds_wgs84": (orange_meta or {}).get("bounds_wgs84"),
        }
        (out_dir / "orange_reseau_georef.json").write_text(
            json.dumps(orange_overlay_meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"  Orange overlay : {orange_overlay_png}", flush=True)

    if "sdeeg" in overlays:
        sdeeg_overlay_png = out_dir / "sdeeg_reseau_georef.png"
        if not imwrite_unicode(sdeeg_overlay_png, overlays["sdeeg"]):
            print(f"Echec ecriture {sdeeg_overlay_png}", file=sys.stderr)
            return 1
        sdeeg_overlay_meta = {
            "crs": "EPSG:4326",
            "operator": "sdeeg",
            "name": "SDEEG - Éclairage Public",
            "bounds_wgs84": meta.get("bounds_wgs84"),
            "maplibre_coordinates": meta.get("maplibre_coordinates"),
            "canvas_size_px": meta.get("canvas_size_px"),
            "meters_per_pixel": meta.get("meters_per_pixel"),
            "source_png": sdeeg_overlay_png.name,
            "native_bounds_wgs84": (sdeeg_meta or {}).get("bounds_wgs84"),
        }
        (out_dir / "sdeeg_reseau_georef.json").write_text(
            json.dumps(sdeeg_overlay_meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"  SDEEG overlay : {sdeeg_overlay_png}", flush=True)

    out_json.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n  PNG  : {out_png}", flush=True)
    print(f"  JSON : {out_json}", flush=True)

    try:
        from export_georef import export_georeferenced_plan, print_export_summary

        print("\n  Export georeference MULTI_RESEAUX...", flush=True)
        geo = export_georeferenced_plan(out_png, meta)
        print_export_summary(geo)
    except Exception as exc:
        print(f"  [warn] Export georef MULTI echoue : {exc}", flush=True)

    print("--- Termine ---", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
