#!/usr/bin/env python3
"""
Extraction des plans SDEEG 33 (eclairage public).

- Pages de detail 1:500 (typ. 3-6 ; page 2 = ensemble 1:1000 ignoree)
- Carroyage WGS84/Pseudo-Mercator EPSG:3857 (OCR des mires)
- Rendu 300 DPI, masque Alpha (reseau + foyers)
- Sorties : export/sdeeg_plan.png + export/sdeeg_plan.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pymupdf as fitz

from extract_dict_metadata import extract_metadata_from_pdf

EARTH_RADIUS = 6378137.0
MAX_LAT = 85.05112878


def expected_meters_per_pixel(scale_denom: float, dpi: float) -> float:
    """
    m/px attendu depuis l'echelle cartouche et le DPI de rendu.
    1 pouce papier = scale_denom * 0.0254 m terrain.
    Ex. 1:500 @ 300 DPI → 0.04233 m/px.
    """
    if scale_denom <= 0 or dpi <= 0:
        return 0.05
    return (float(scale_denom) * 0.0254) / float(dpi)


def affine_plausible(
    ax: float,
    ay: float,
    scale_denom: float,
    dpi: float,
    *,
    loose: bool = False,
) -> bool:
    """
    Rejette les affines aberrantes (ex. vision GCP → hauteur ~8 km).
    |ax| et |ay| doivent etre proches de l'echelle attendue et entre eux.
    """
    exp = expected_meters_per_pixel(scale_denom, dpi)
    lo = exp * (0.25 if loose else 0.35)
    hi = exp * (4.0 if loose else 3.0)
    mx, my = abs(float(ax)), abs(float(ay))
    if mx < 1e-9 or my < 1e-9:
        return False
    if not (lo <= mx <= hi and lo <= my <= hi):
        return False
    if max(mx, my) / min(mx, my) > (3.0 if loose else 2.5):
        return False
    return True


def imwrite_unicode(path: str | Path, image: np.ndarray) -> bool:
    path = Path(path)
    ext = path.suffix if path.suffix else ".png"
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        return False
    buf.tofile(str(path))
    return True


def pixmap_to_bgr(pixmap) -> np.ndarray:
    img = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
        pixmap.height, pixmap.width, pixmap.n
    )
    if pixmap.n == 4:
        return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    if pixmap.n == 1:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def mercator_to_lonlat(x: float, y: float) -> tuple[float, float]:
    lon = math.degrees(x / EARTH_RADIUS)
    lat = math.degrees(2 * math.atan(math.exp(y / EARTH_RADIUS)) - math.pi / 2)
    return lon, lat


def _norm(text: str) -> str:
    t = text.lower()
    for a, b in (
        ("é", "e"),
        ("è", "e"),
        ("ê", "e"),
        ("à", "a"),
        ("ù", "u"),
        ("ô", "o"),
        ("î", "i"),
        ("ç", "c"),
        ("\u00a0", " "),
    ):
        t = t.replace(a, b)
    return " ".join(t.split())


def parse_cartouche(text: str) -> dict:
    """EPSG + echelle + categorie depuis le texte PDF."""
    n = _norm(text)
    epsg = 3857
    m = re.search(r"epsg\s*:?\s*(\d+)", n)
    if m:
        epsg = int(m.group(1))

    scale_denom = None
    # "Echelle : 1:500" (OCR PDF parfois sans accent → "chelle")
    for pat in (
        r"e?chelle\s*:?\s*1\s*[/:]\s*(\d{2,5})",
        r"1\s*[/:]\s*(\d{2,5})\s*---",
    ):
        m = re.search(pat, n)
        if m:
            scale_denom = int(m.group(1))
            break
    if scale_denom is None:
        scale_denom = 0

    is_recepisse = "recepisse" in n or "elements generaux de reponse" in n
    is_ensemble = "plan d'ensemble" in n or "plan d ensemble" in n
    has_carroyage = (
        "carroyage" in n
        or "pseudo-mercator" in n
        or ("epsg" in n and "3857" in n)
    )
    is_detail = (
        has_carroyage
        and scale_denom == 500
        and not is_recepisse
        and not is_ensemble
    )

    return {
        "epsg": epsg,
        "scale_denominator": scale_denom or 500,
        "is_detail": is_detail,
        "is_ensemble": is_ensemble and has_carroyage,
        "has_carroyage": has_carroyage,
        "category": "Eclairage Public" if "eclairage" in n else None,
    }


def detect_detail_pages(doc: fitz.Document) -> list[int]:
    """
    Indices 0-based des pages de detail 1:500 (carroyage EPSG:3857).
    Fallback : pages 3..6 (index 2..5).
    """
    found: list[int] = []
    for i in range(doc.page_count):
        page = doc.load_page(i)
        text = page.get_text("text") or ""
        meta = parse_cartouche(text)
        if meta["is_detail"]:
            found.append(i)
    if found:
        return found
    return [i for i in range(2, min(6, doc.page_count))]


def detect_useful_map_frame(img_bgr: np.ndarray) -> tuple[int, int, int, int]:
    """Rogne bandeaux / cartouche ; retourne (x, y, w, h)."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    white = gray >= 248
    row_white = white.mean(axis=1)
    col_white = white.mean(axis=0)

    y0 = 0
    while y0 < int(h * 0.12) and row_white[y0] > 0.82:
        y0 += 1
    y0 = min(h - 10, max(y0, int(h * 0.04)))

    y1 = h - 1
    while y1 > int(h * 0.72) and row_white[y1] > 0.75:
        y1 -= 1
    # Cartouche bas SDEEG ~18-22 %
    y1 = min(y1, int(h * 0.78))
    y1 = max(y0 + 10, y1)

    x0 = 0
    while x0 < int(w * 0.12) and col_white[x0] > 0.72:
        x0 += 1
    x0 = min(w - 10, max(x0, int(w * 0.03)))

    x1 = w - 1
    while x1 > int(w * 0.88) and col_white[x1] > 0.85:
        x1 -= 1
    x1 = max(x0 + 10, x1)

    roi = gray[y0 : y1 + 1, x0 : x1 + 1]
    content = roi < 245
    if np.any(content):
        ys, xs = np.where(content)
        x_lo = int(np.percentile(xs, 0.5))
        x_hi = int(np.percentile(xs, 99.5))
        y_lo = int(np.percentile(ys, 0.5))
        y_hi = int(np.percentile(ys, 99.5))
        x0 = x0 + x_lo
        y0 = y0 + y_lo
        x1 = x0 + (x_hi - x_lo)
        y1 = y0 + (y_hi - y_lo)

    trim_top = int((y1 - y0 + 1) * 0.01)
    trim_bot = int((y1 - y0 + 1) * 0.02)
    trim_left = int((x1 - x0 + 1) * 0.01)
    trim_right = int((x1 - x0 + 1) * 0.01)
    y0 = min(y1 - 10, y0 + trim_top)
    y1 = max(y0 + 10, y1 - trim_bot)
    x0 = min(x1 - 10, x0 + trim_left)
    x1 = max(x0 + 10, x1 - trim_right)

    bw = max(10, x1 - x0 + 1)
    bh = max(10, y1 - y0 + 1)
    x0 = int(np.clip(x0, 0, w - 10))
    y0 = int(np.clip(y0, 0, h - 10))
    bw = int(min(bw, w - x0))
    bh = int(min(bh, h - y0))
    return x0, y0, bw, bh


def _get_ocr():
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError as exc:
        raise RuntimeError(
            "rapidocr-onnxruntime requis pour le carroyage SDEEG. "
            "Installez : pip install rapidocr-onnxruntime"
        ) from exc
    return RapidOCR()


def ocr_y_ticks(img_bgr: np.ndarray, ocr) -> list[tuple[float, float]]:
    """Mires Y (nord) sur la bande gauche → (mercator_y, pixel_y)."""
    h, w = img_bgr.shape[:2]
    y0, y1 = 0, int(h * 0.78)
    x0, x1 = 0, min(280, int(w * 0.12))
    left = img_bgr[y0:y1, x0:x1]
    big = cv2.resize(left, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    res, _ = ocr(big)
    ticks: list[tuple[float, float]] = []
    for it in res or []:
        txt = re.sub(r"[^0-9-]", "", str(it[1]))
        if not re.fullmatch(r"\d{7}", txt):
            continue
        val = float(txt)
        # Pseudo-Mercator Y France ~ 5.0e6 .. 6.5e6
        if not (4.5e6 <= val <= 7.0e6):
            continue
        box = it[0]
        cy = ((box[0][1] + box[2][1]) / 2.0) / 2.0 + y0
        ticks.append((val, float(cy)))
    ticks.sort(key=lambda t: t[1])
    # Dedup proche
    cleaned: list[tuple[float, float]] = []
    for v, py in ticks:
        if cleaned and abs(py - cleaned[-1][1]) < 40:
            continue
        cleaned.append((v, py))
    return cleaned


def ocr_x_ticks(img_bgr: np.ndarray, ocr) -> list[tuple[float, float]]:
    """Mires X (est) sur la bande haute (texte vertical) → (mercator_x, pixel_x)."""
    h, w = img_bgr.shape[:2]
    ty0, ty1 = 30, min(300, int(h * 0.12))
    tx0, tx1 = 180, int(w * 0.78)
    top = img_bgr[ty0:ty1, tx0:tx1]
    th, tw = top.shape[:2]
    rot = cv2.rotate(top, cv2.ROTATE_90_CLOCKWISE)
    big = cv2.resize(rot, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    res, _ = ocr(big)
    ticks: list[tuple[float, float]] = []
    for it in res or []:
        raw = str(it[1])
        txt = re.sub(r"[^0-9-]", "", raw)
        m = re.fullmatch(r"(-\d{5,7})", txt)
        if not m:
            continue
        val = float(m.group(1))
        # Pseudo-Mercator X France atlantique ~ -1e5 .. 5e5
        if not (-2.0e5 <= val <= 5.0e5):
            continue
        box = it[0]
        ncx = ((box[0][0] + box[2][0]) / 2.0) / 2.0
        ncy = ((box[0][1] + box[2][1]) / 2.0) / 2.0
        # rot 90 CW : new_x = old_y, new_y = tw-1-old_x
        # → old_x = tw-1-new_y donne X inverses (est a gauche).
        # Les etiquettes sont lues du bas vers le haut apres rotation :
        # old_x = new_y aligne ouest (gauche) → est (droite).
        old_x = ncy
        full_x = tx0 + old_x
        ticks.append((val, float(full_x)))
    ticks.sort(key=lambda t: t[1])
    cleaned: list[tuple[float, float]] = []
    for v, px in ticks:
        if cleaned and abs(px - cleaned[-1][1]) < 40:
            continue
        cleaned.append((v, px))
    return cleaned


def fit_linear(ticks: list[tuple[float, float]]) -> tuple[float, float]:
    """
    Fit merc = a * pixel + b (moindres carres).
    ticks = [(merc, pixel), ...]
    """
    if len(ticks) < 2:
        raise ValueError(f"Pas assez de mires pour le fit lineaire ({len(ticks)})")
    ys = np.array([t[0] for t in ticks], dtype=np.float64)
    xs = np.array([t[1] for t in ticks], dtype=np.float64)
    a, b = np.polyfit(xs, ys, 1)
    return float(a), float(b)


def extract_sdeeg_alpha(
    img_bgr: np.ndarray,
    lum_thr: int = 240,
    sat_boost: float = 1.40,
    dilate: int = 1,
) -> np.ndarray:
    """
    Isole le reseau d'eclairage (lignes vertes) + foyers (croix / cercles rouges).

    Fond de page (blanc / gris clair, luminance >= lum_thr, faible saturation)
    → Alpha = 0 (meme principe Enedis / Eau). Cadastre gris sombre non colore
    egalement ecarte.
    """
    if img_bgr.ndim == 2:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    elif img_bgr.shape[2] == 4:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_BGRA2BGR)

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    # Fond clair / pale → transparent (comme Enedis/Eau)
    is_background = (gray.astype(np.int16) >= int(lum_thr)) & (s < 35)

    # Vert eclairage (lignes)
    is_green = (h >= 35) & (h <= 95) & (s >= 40) & (v <= 235) & ~is_background
    # Rouge foyers / candelabres / armoires
    is_red = (
        ((h <= 12) | (h >= 165))
        & (s >= 50)
        & (v >= 35)
        & (v <= 245)
        & ~is_background
    )

    keep = is_green | is_red
    alpha = np.where(keep, np.uint8(255), np.uint8(0))
    # Securite : tout pixel clair reste transparent
    alpha[is_background] = 0
    alpha[gray >= lum_thr] = 0

    k_open = np.ones((2, 2), np.uint8)
    alpha = cv2.morphologyEx(alpha, cv2.MORPH_OPEN, k_open, iterations=1)
    if dilate > 0:
        k = np.ones((dilate + 1, dilate + 1), np.uint8)
        alpha = cv2.dilate(alpha, k, iterations=1)
        # Ne pas re-opacifier le fond clair apres dilate
        alpha[gray >= lum_thr] = 0

    hsv_f = hsv.astype(np.float32)
    hsv_f[:, :, 1] = np.clip(hsv_f[:, :, 1] * float(sat_boost), 0, 255)
    boosted = cv2.cvtColor(hsv_f.astype(np.uint8), cv2.COLOR_HSV2BGR)

    out = cv2.cvtColor(boosted, cv2.COLOR_BGR2BGRA)
    out[:, :, 3] = alpha
    out[alpha == 0, :3] = 0
    return out


def corners_from_affine(
    ax: float,
    bx: float,
    ay: float,
    by: float,
    x0: int,
    y0: int,
    bw: int,
    bh: int,
) -> dict:
    """Coins NW/NE/SE/SW en WGS84 depuis affine mercator sur pixels page."""

    def px_to_ll(px: float, py: float) -> tuple[float, float]:
        mx = ax * px + bx
        my = ay * py + by
        return mercator_to_lonlat(mx, my)

    # Coins du crop (pixels page)
    nw = px_to_ll(x0, y0)
    ne = px_to_ll(x0 + bw - 1, y0)
    se = px_to_ll(x0 + bw - 1, y0 + bh - 1)
    sw = px_to_ll(x0, y0 + bh - 1)

    lons = [nw[0], ne[0], se[0], sw[0]]
    lats = [nw[1], ne[1], se[1], sw[1]]
    return {
        "corners_wgs84": {
            "NW": {"longitude": nw[0], "latitude": nw[1]},
            "NE": {"longitude": ne[0], "latitude": ne[1]},
            "SE": {"longitude": se[0], "latitude": se[1]},
            "SW": {"longitude": sw[0], "latitude": sw[1]},
        },
        "bounds_wgs84": {
            "west": min(lons),
            "east": max(lons),
            "south": min(lats),
            "north": max(lats),
        },
        "maplibre_coordinates": [
            [nw[0], nw[1]],
            [ne[0], ne[1]],
            [se[0], se[1]],
            [sw[0], sw[1]],
        ],
    }


def mosaic_folios(
    folios: list[dict],
    target_mpp: float | None = None,
) -> tuple[np.ndarray, dict]:
    """
    Assemble les dalles Alpha sur un canevas commun (EPSG:3857).
    Chaque folio : {layer_bgra, ax,bx,ay,by, x0,y0,bw,bh, page}
    """
    if not folios:
        raise ValueError("Aucun folio a assembler")

    # Emprise mercator globale via coins crop
    all_mx: list[float] = []
    all_my: list[float] = []
    mpps: list[float] = []
    for f in folios:
        ax, bx, ay, by = f["ax"], f["bx"], f["ay"], f["by"]
        x0, y0, bw, bh = f["x0"], f["y0"], f["bw"], f["bh"]
        mpps.append(abs(ax))
        mpps.append(abs(ay))
        for px, py in (
            (x0, y0),
            (x0 + bw - 1, y0),
            (x0 + bw - 1, y0 + bh - 1),
            (x0, y0 + bh - 1),
        ):
            all_mx.append(ax * px + bx)
            all_my.append(ay * py + by)

    mpp = float(target_mpp) if target_mpp else float(np.median(mpps))
    min_x, max_x = min(all_mx), max(all_mx)
    min_y, max_y = min(all_my), max(all_my)
    # Petite marge
    pad = mpp * 8
    min_x -= pad
    max_x += pad
    min_y -= pad
    max_y += pad

    canvas_w = max(64, int(math.ceil((max_x - min_x) / mpp)) + 1)
    canvas_h = max(64, int(math.ceil((max_y - min_y) / mpp)) + 1)
    canvas = np.zeros((canvas_h, canvas_w, 4), dtype=np.uint8)

    def merc_to_canvas(mx: float, my: float) -> tuple[float, float]:
        return (mx - min_x) / mpp, (max_y - my) / mpp

    for f in folios:
        layer = f["layer"]
        ax, bx, ay, by = f["ax"], f["bx"], f["ay"], f["by"]
        x0, y0, bw, bh = f["x0"], f["y0"], f["bw"], f["bh"]
        lh, lw = layer.shape[:2]
        src = np.float32([[0, 0], [lw - 1, 0], [lw - 1, lh - 1], [0, lh - 1]])
        corners_m = [
            (ax * x0 + bx, ay * y0 + by),
            (ax * (x0 + bw - 1) + bx, ay * y0 + by),
            (ax * (x0 + bw - 1) + bx, ay * (y0 + bh - 1) + by),
            (ax * x0 + bx, ay * (y0 + bh - 1) + by),
        ]
        dst = np.float32([merc_to_canvas(mx, my) for mx, my in corners_m])
        H = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(
            layer,
            H,
            (canvas_w, canvas_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )
        # Alpha over
        src_a = warped[:, :, 3].astype(np.float32) / 255.0
        dst_a = canvas[:, :, 3].astype(np.float32) / 255.0
        out_a = src_a + dst_a * (1.0 - src_a)
        for c in range(3):
            canvas[:, :, c] = np.clip(
                warped[:, :, c].astype(np.float32) * src_a
                + canvas[:, :, c].astype(np.float32) * dst_a * (1.0 - src_a),
                0,
                255,
            ).astype(np.uint8)
        canvas[:, :, 3] = np.clip(out_a * 255.0, 0, 255).astype(np.uint8)

    # Bounds WGS84 du canevas
    nw = mercator_to_lonlat(min_x, max_y)
    ne = mercator_to_lonlat(max_x, max_y)
    se = mercator_to_lonlat(max_x, min_y)
    sw = mercator_to_lonlat(min_x, min_y)
    geo = {
        "meters_per_pixel": mpp,
        "extent_m": {"width": max_x - min_x, "height": max_y - min_y},
        "mercator_extent": {
            "min_x": min_x,
            "max_x": max_x,
            "min_y": min_y,
            "max_y": max_y,
        },
        "bounds_wgs84": {
            "west": min(nw[0], sw[0]),
            "east": max(ne[0], se[0]),
            "south": min(sw[1], se[1]),
            "north": max(nw[1], ne[1]),
        },
        "corners_wgs84": {
            "NW": {"longitude": nw[0], "latitude": nw[1]},
            "NE": {"longitude": ne[0], "latitude": ne[1]},
            "SE": {"longitude": se[0], "latitude": se[1]},
            "SW": {"longitude": sw[0], "latitude": sw[1]},
        },
        "maplibre_coordinates": [
            [nw[0], nw[1]],
            [ne[0], ne[1]],
            [se[0], se[1]],
            [sw[0], sw[1]],
        ],
    }
    return canvas, geo


def process_folio(
    page: fitz.Page,
    page_num_1based: int,
    dpi: int,
    ocr,
) -> dict:
    text = page.get_text("text") or ""
    cartouche = parse_cartouche(text)
    # Enrichit via detect_crs
    try:
        from detect_crs import detect_crs_from_text

        crs_det = detect_crs_from_text(text)
        if crs_det.confidence >= 0.6:
            cartouche["epsg"] = crs_det.epsg
            cartouche["crs_detection"] = crs_det.to_dict()
    except Exception:
        cartouche["crs_detection"] = None

    zoom = dpi / 72.0
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    full = pixmap_to_bgr(pix)
    print(
        f"  Page {page_num_1based} : {full.shape[1]}x{full.shape[0]} "
        f"@ {dpi} DPI  echelle 1:{cartouche['scale_denominator']}",
        flush=True,
    )

    epsg = int(cartouche.get("epsg") or 3857)
    scale_denom = float(cartouche.get("scale_denominator") or 500)
    exp_mpp = expected_meters_per_pixel(scale_denom, dpi)
    ax = bx = ay = by = None
    georef_meta: dict = {}
    y_ticks: list[tuple[float, float]] = []
    x_ticks: list[tuple[float, float]] = []

    # 1) Priorite SDEEG : mires OCR du carroyage (fiable a 1:500)
    #    Le georef vision produit souvent des affines aberrantes (hauteur ~km).
    try:
        y_ticks = ocr_y_ticks(full, ocr)
        x_ticks = ocr_x_ticks(full, ocr)
        print(f"    Mires Y : {len(y_ticks)}  X : {len(x_ticks)}", flush=True)
        if len(y_ticks) >= 2 and len(x_ticks) >= 2:
            ay_try, by_try = fit_linear(y_ticks)
            ax_try, bx_try = fit_linear(x_ticks)
            if affine_plausible(ax_try, ay_try, scale_denom, dpi):
                ax, bx, ay, by = ax_try, bx_try, ay_try, by_try
                georef_meta = {
                    "georef_method": "carroyage_ocr_linear_fit",
                    "georef_ok": True,
                    "georef_fallback": False,
                    "expected_meters_per_pixel": exp_mpp,
                    "x_ticks": [{"mercator": v, "pixel": p} for v, p in x_ticks],
                    "y_ticks": [{"mercator": v, "pixel": p} for v, p in y_ticks],
                }
                print(
                    f"    Georef OCR OK  mpp~{max(abs(ax), abs(ay)):.5f} "
                    f"(attendu {exp_mpp:.5f})",
                    flush=True,
                )
            else:
                print(
                    f"    OCR affine hors echelle "
                    f"(ax={ax_try:.5f}, ay={ay_try:.5f}, attendu~{exp_mpp:.5f}) "
                    f"-> vision",
                    flush=True,
                )
    except Exception as exc:
        print(f"    OCR carroyage indisponible ({exc}) -> vision", flush=True)

    # 2) Fallback : georef vision, uniquement si mpp coherent avec l'echelle
    if ax is None or ay is None:
        try:
            from georef_vision import georeference_image

            vision = georeference_image(full, epsg, min_gcps=3, prefer_margins=True)
            if vision.ok and vision.affine_2x3 is not None:
                M = np.asarray(vision.affine_2x3, dtype=np.float64)
                ax_try, bx_try = float(M[0, 0]), float(M[0, 2])
                ay_try, by_try = float(M[1, 1]), float(M[1, 2])
                mpp_v = float(vision.meters_per_pixel or max(abs(ax_try), abs(ay_try)))
                if affine_plausible(ax_try, ay_try, scale_denom, dpi, loose=True) and (
                    exp_mpp * 0.25 <= mpp_v <= exp_mpp * 4.0
                ):
                    ax, bx, ay, by = ax_try, bx_try, ay_try, by_try
                    georef_meta = vision.to_meta()
                    georef_meta["expected_meters_per_pixel"] = exp_mpp
                    print(
                        f"    Georef vision OK rms={vision.rms_m:.3f} m  "
                        f"mpp={mpp_v:.5f}",
                        flush=True,
                    )
                else:
                    print(
                        f"    Georef vision REJETE (mpp={mpp_v:.5f}, "
                        f"ax={ax_try:.5f}, ay={ay_try:.5f}, attendu~{exp_mpp:.5f})",
                        flush=True,
                    )
            else:
                print(
                    f"    Georef vision fallback ({vision.method})",
                    flush=True,
                )
        except Exception as exc:
            print(f"    Georef vision indisponible ({exc})", flush=True)

    # 3) Dernier recours : OCR meme si un peu hors plage stricte
    if (ax is None or ay is None) and len(y_ticks) >= 2 and len(x_ticks) >= 2:
        ay, by = fit_linear(y_ticks)
        ax, bx = fit_linear(x_ticks)
        if affine_plausible(ax, ay, scale_denom, dpi, loose=True):
            georef_meta = {
                "georef_method": "carroyage_ocr_linear_fit_loose",
                "georef_ok": True,
                "georef_fallback": True,
                "expected_meters_per_pixel": exp_mpp,
                "x_ticks": [{"mercator": v, "pixel": p} for v, p in x_ticks],
                "y_ticks": [{"mercator": v, "pixel": p} for v, p in y_ticks],
            }
            print("    Georef OCR (plage elargie) retenu", flush=True)
        else:
            ax = bx = ay = by = None

    if ax is None or ay is None:
        raise ValueError(
            f"Page {page_num_1based}: georef impossible "
            f"(OCR Y={len(y_ticks)}, X={len(x_ticks)}, echelle 1:{int(scale_denom)})"
        )

    print(
        f"    Affine X: m={ax:.6f} px+{bx:.1f}  Y: m={ay:.6f} px+{by:.1f}",
        flush=True,
    )

    x0, y0, bw, bh = detect_useful_map_frame(full)
    # Emprise cadre utile (controle anti-aberration)
    extent_w_m = abs(ax) * bw
    extent_h_m = abs(ay) * bh
    print(
        f"    Cadre {bw}x{bh} @ ({x0},{y0})  "
        f"emprise~{extent_w_m:.1f}x{extent_h_m:.1f} m",
        flush=True,
    )
    if extent_h_m > 400 or extent_w_m > 1200:
        raise ValueError(
            f"Page {page_num_1based}: emprise aberrante "
            f"{extent_w_m:.0f}x{extent_h_m:.0f} m (attendu ~100-250 m de haut)"
        )

    crop = full[y0 : y0 + bh, x0 : x0 + bw].copy()
    layer = extract_sdeeg_alpha(crop)
    try:
        from clean_overlays import clean_overlay, force_light_background_transparent

        layer, _clean = clean_overlay(
            layer,
            operator="sdeeg",
            debug_dir=None,
            fill_rgb_white=False,
        )
        layer = force_light_background_transparent(layer, lum_thr=240)
    except Exception as exc:
        print(f"    [warn] clean_overlays : {exc}", flush=True)
        try:
            from clean_overlays import force_light_background_transparent

            layer = force_light_background_transparent(layer, lum_thr=240)
        except Exception:
            pass
    ink = int(np.count_nonzero(layer[:, :, 3]))
    print(f"    pixels reseau={ink}", flush=True)

    # Emprise : preferer affine complete vision si dispo ET deja validee
    if georef_meta.get("affine_pixel_to_crs") and not georef_meta.get(
        "georef_fallback", True
    ):
        from georef_vision import corners_wgs84_from_affine

        A = np.asarray(georef_meta["affine_pixel_to_crs"], dtype=np.float64)
        A_crop = A.copy()
        A_crop[0, 2] = A[0, 0] * x0 + A[0, 1] * y0 + A[0, 2]
        A_crop[1, 2] = A[1, 0] * x0 + A[1, 1] * y0 + A[1, 2]
        geo = corners_wgs84_from_affine(A_crop, bw, bh, epsg)
        georef_meta["affine_pixel_to_crs"] = A_crop.tolist()
    else:
        geo = corners_from_affine(ax, bx, ay, by, x0, y0, bw, bh)

    return {
        "page": page_num_1based,
        "cartouche": cartouche,
        "ax": ax,
        "bx": bx,
        "ay": ay,
        "by": by,
        "x0": x0,
        "y0": y0,
        "bw": bw,
        "bh": bh,
        "layer": layer,
        "y_ticks": [{"mercator": v, "pixel": p} for v, p in y_ticks],
        "x_ticks": [{"mercator": v, "pixel": p} for v, p in x_ticks],
        "bounds_wgs84": geo["bounds_wgs84"],
        "corners_wgs84": geo["corners_wgs84"],
        "maplibre_coordinates": geo["maplibre_coordinates"],
        "meters_per_pixel_x": abs(ax),
        "meters_per_pixel_y": abs(ay),
        "extent_m": {"width": extent_w_m, "height": extent_h_m},
        "image_full_px": {"width": int(full.shape[1]), "height": int(full.shape[0])},
        "ink_pixels": ink,
        "georef": georef_meta,
    }


def process_pdf(
    pdf_path: str | Path,
    output_dir: str | Path,
    dpi: int = 300,
    save_tiles: bool = False,
) -> tuple[Path, Path]:
    pdf_path = Path(pdf_path).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF introuvable : {pdf_path}")

    ocr = _get_ocr()
    doc = fitz.open(pdf_path)
    try:
        page_idxs = detect_detail_pages(doc)
        if not page_idxs:
            raise ValueError("Aucune page de detail 1:500 detectee")
        print(
            f"  Pages detail : {[i + 1 for i in page_idxs]}",
            flush=True,
        )

        folios: list[dict] = []
        for idx in page_idxs:
            folio = process_folio(doc.load_page(idx), idx + 1, dpi, ocr)
            folios.append(folio)
            if save_tiles:
                tile_png = output_dir / f"sdeeg_page_{idx + 1}.png"
                imwrite_unicode(tile_png, folio["layer"])
                tile_meta = {
                    k: v
                    for k, v in folio.items()
                    if k != "layer"
                }
                (output_dir / f"sdeeg_page_{idx + 1}.json").write_text(
                    json.dumps(tile_meta, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

        mosaic, geo = mosaic_folios(folios)
        ext_h = float(geo.get("extent_m", {}).get("height") or 0)
        ext_w = float(geo.get("extent_m", {}).get("width") or 0)
        if ext_h > 500 or ext_w > 2000:
            raise ValueError(
                f"Mosaique emprise aberrante {ext_w:.0f}x{ext_h:.0f} m "
                f"(hauteur attendue < 500 m pour dalles 1:500)"
            )

        try:
            from clean_overlays import (
                clean_overlay,
                force_light_background_transparent,
            )

            mosaic, clean_info = clean_overlay(
                mosaic,
                operator="sdeeg",
                debug_dir=output_dir,
                fill_rgb_white=False,
            )
            mosaic = force_light_background_transparent(mosaic, lum_thr=240)
            print(
                f"  Clean overlays : {clean_info.pixels_masked} px masques "
                f"({len(clean_info.boxes)} zones)",
                flush=True,
            )
        except Exception as exc:
            clean_info = None
            print(f"  [warn] clean_overlays : {exc}", flush=True)
            try:
                from clean_overlays import force_light_background_transparent

                mosaic = force_light_background_transparent(mosaic, lum_thr=240)
            except Exception:
                pass

        ink = int(np.count_nonzero(mosaic[:, :, 3]))
        print(
            f"  Mosaique : {mosaic.shape[1]}x{mosaic.shape[0]}  "
            f"mpp={geo['meters_per_pixel']:.5f}  "
            f"emprise={ext_w:.1f}x{ext_h:.1f} m  ink={ink}",
            flush=True,
        )
        print("  Emprise WGS84 :", geo["bounds_wgs84"], flush=True)

        out_png = output_dir / "sdeeg_plan.png"
        out_json = output_dir / "sdeeg_plan.json"
        if not imwrite_unicode(out_png, mosaic):
            raise RuntimeError(f"Echec ecriture {out_png}")

        scale = folios[0]["cartouche"]["scale_denominator"]
        epsg = folios[0]["cartouche"]["epsg"]
        meta = {
            "source": pdf_path.name,
            "source_path": str(pdf_path),
            "operator": "SDEEG",
            "operator_label": "SDEEG - Eclairage Public",
            "network_category": "Eclairage Public",
            "pages_source": [f["page"] for f in folios],
            "dpi": dpi,
            "crs_source": f"EPSG:{epsg}",
            "crs_output": "EPSG:4326",
            "projected_crs": f"EPSG:{epsg}",
            "scale_denominator": scale,
            "image_size_px": {
                "width": int(mosaic.shape[1]),
                "height": int(mosaic.shape[0]),
            },
            "meters_per_pixel": geo["meters_per_pixel"],
            "extent_m": geo["extent_m"],
            "mercator_extent": geo["mercator_extent"],
            "bounds_wgs84": geo["bounds_wgs84"],
            "corners_wgs84": geo["corners_wgs84"],
            "maplibre_coordinates": geo["maplibre_coordinates"],
            "clean_overlays": clean_info.to_dict() if clean_info else None,
            "folios": [
                {
                    "page": f["page"],
                    "bounds_wgs84": f["bounds_wgs84"],
                    "corners_wgs84": f["corners_wgs84"],
                    "meters_per_pixel_x": f["meters_per_pixel_x"],
                    "meters_per_pixel_y": f["meters_per_pixel_y"],
                    "crop_px": {
                        "x": f["x0"],
                        "y": f["y0"],
                        "w": f["bw"],
                        "h": f["bh"],
                    },
                    "ink_pixels": f["ink_pixels"],
                    "x_ticks": f["x_ticks"],
                    "y_ticks": f["y_ticks"],
                    "georef": f.get("georef"),
                }
                for f in folios
            ],
            "alpha_extract": {
                "method": "green_red_dark_network",
                "sat_boost": 1.40,
                "dilate_kernel": [1, 1],
            },
            "georef_method": (
                (folios[0].get("georef") or {}).get("georef_method")
                or "carroyage_ocr_linear_fit"
            ),
            "crs_detection": (folios[0].get("cartouche") or {}).get("crs_detection"),
            "gcps": (folios[0].get("georef") or {}).get("gcps"),
            "affine_pixel_to_crs": (folios[0].get("georef") or {}).get(
                "affine_pixel_to_crs"
            ),
            "georef_rms_m": (folios[0].get("georef") or {}).get("georef_rms_m"),
        }
        try:
            meta["metadata"] = extract_metadata_from_pdf(
                str(pdf_path), operator="sdeeg"
            )
            print(
                f"  Metadata DICT : urgence={meta['metadata'].get('urgence_tel')}  "
                f"classe={meta['metadata'].get('classe_precision')}  "
                f"ref={meta['metadata'].get('reference')}",
                flush=True,
            )
        except Exception as exc:
            print(f"  [warn] metadata SDEEG : {exc}", flush=True)
            meta["metadata"] = None
        out_json.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return out_png, out_json
    finally:
        doc.close()


def main(argv=None) -> int:
    root = Path(__file__).resolve().parent.parent
    default_pdf = (
        root / "data" / "2026011000029D_Reponse_SDEEG-33_467786026.pdf"
    )
    parser = argparse.ArgumentParser(
        description="Extrait les plans SDEEG 33 (eclairage public) + carroyage + Alpha."
    )
    parser.add_argument("pdf", nargs="?", type=Path, default=None)
    parser.add_argument("-o", "--output", type=Path, default=root / "export")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument(
        "--tiles",
        action="store_true",
        help="Exporte aussi sdeeg_page_N.png/json par folio",
    )
    args = parser.parse_args(argv)

    pdf_path = args.pdf
    if pdf_path is None:
        candidates = [
            default_pdf,
            root / "2026011000029D_Reponse_SDEEG-33_467786026.pdf",
        ]
        pdf_path = next((p for p in candidates if p.is_file()), None)
        if pdf_path is None:
            print(
                "PDF SDEEG introuvable. Passez le chemin en argument.\n"
                "Exemple : py parse_sdeeg.py "
                "\"...\\2026011000029D_Reponse_SDEEG-33_467786026.pdf\"",
                file=sys.stderr,
            )
            return 1

    pdf_path = pdf_path.resolve()
    if not pdf_path.is_file():
        print(f"Fichier introuvable : {pdf_path}", file=sys.stderr)
        return 1

    print(f"--- Extraction SDEEG : {pdf_path.name} ---", flush=True)
    try:
        png, js = process_pdf(
            pdf_path,
            args.output.resolve(),
            dpi=args.dpi,
            save_tiles=args.tiles,
        )
    except Exception as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 1

    print(f"OK : {png}", flush=True)
    print(f"OK : {js}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
