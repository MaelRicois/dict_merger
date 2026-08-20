#!/usr/bin/env python3
"""
Extraction du plan Orange (reponse DICT).

- Page 2 (plan) : GPS WGS84 (lon/lat) = coin Sud-Est (Bottom-Right) du cadre
  cartographique, echelle 1:1000, EPSG:3857 (affichage) / calage metrique L93
- Emprise : ancre BR + largeur/hauteur utiles (echelle papier × DPI)
- Rendu 300 DPI, rognage cartouche, masque Alpha reseau
- Sorties : export/orange_plan.png + export/orange_plan.json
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

from extract_dict_metadata import extract_metadata_from_pdf, read_pdf_text

EARTH_RADIUS = 6378137.0
MAX_LAT = 85.05112878

try:
    from pyproj import Transformer
except ImportError:  # pragma: no cover
    Transformer = None  # type: ignore[misc, assignment]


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


def lonlat_to_mercator(lon: float, lat: float) -> tuple[float, float]:
    lat = max(min(lat, MAX_LAT), -MAX_LAT)
    x = math.radians(lon) * EARTH_RADIUS
    y = math.log(math.tan(math.pi / 4 + math.radians(lat) / 2)) * EARTH_RADIUS
    return x, y


def mercator_to_lonlat(x: float, y: float) -> tuple[float, float]:
    lon = math.degrees(x / EARTH_RADIUS)
    lat = math.degrees(2 * math.atan(math.exp(y / EARTH_RADIUS)) - math.pi / 2)
    return lon, lat


def meters_per_pixel_paper(scale_denom: float, dpi: float) -> float:
    return float(scale_denom) * 0.0254 / float(dpi)


def normalize_wgs84_lon_lat(lon: float, lat: float) -> tuple[float, float]:
    """
    Garantit (longitude, latitude) pour la France metropolitaine.
    Corrige une inversion classique si lon ressemble a une latitude (~44)
    et lat a une longitude (~ -0.5).
    """
    def is_plausible_lat(v: float) -> bool:
        return 41.0 <= v <= 52.0

    def is_plausible_lon_fr(v: float) -> bool:
        return -10.0 <= v <= 15.0

    if is_plausible_lon_fr(lon) and is_plausible_lat(lat):
        return float(lon), float(lat)
    if is_plausible_lon_fr(lat) and is_plausible_lat(lon):
        print(
            f"  [warn] lon/lat inverses detectes ({lon}, {lat}) -> "
            f"correction ({lat}, {lon})",
            flush=True,
        )
        return float(lat), float(lon)
    # Hors heuristique France : si |a|>20 et |b|<20, a est probablement lat
    if abs(lon) > 20 and abs(lat) < 20:
        print(
            f"  [warn] lon/lat suspects ({lon}, {lat}) -> swap",
            flush=True,
        )
        return float(lat), float(lon)
    return float(lon), float(lat)


def parse_orange_metadata(text: str) -> dict:
    """
    Extrais lon/lat, echelle et EPSG depuis le cartouche page 2.
    Enrichi via detect_crs quand disponible.

    Convention WGS84 :
      lon (X) ≈ -0.50 en Gironde
      lat (Y) ≈ 44.82 en Gironde
    """
    lon_m = re.search(r"lon\s*:\s*(-?\d+(?:\.\d+)?)", text, re.IGNORECASE)
    lat_m = re.search(r"lat\s*:\s*(-?\d+(?:\.\d+)?)", text, re.IGNORECASE)
    if not lon_m or not lat_m:
        raise ValueError("Coordonnees GPS (lon/lat) introuvables dans le cartouche Orange")

    lon = float(lon_m.group(1))
    lat = float(lat_m.group(1))
    lon, lat = normalize_wgs84_lon_lat(lon, lat)

    scale_denom = None
    for pat in (
        r"echelle\s*:?\s*1\s*[/:]\s*(\d{2,5})",
        r"1\s*[/:]\s*(\d{2,5})",
    ):
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            scale_denom = int(m.group(1))
            break
    if scale_denom is None:
        scale_denom = 1000

    epsg = 3857
    crs_detection = None
    try:
        from detect_crs import detect_crs_from_text

        crs_detection = detect_crs_from_text(text)
        # Orange : centre GPS WGS84 ; projection d'affichage souvent 3857
        if crs_detection.epsg in (3857, 4326, 2154) or crs_detection.confidence >= 0.7:
            epsg = crs_detection.epsg if crs_detection.epsg != 4326 else 3857
    except Exception:
        m_epsg = re.search(r"EPSG\s*:?\s*(\d+)", text, re.IGNORECASE)
        if m_epsg:
            epsg = int(m_epsg.group(1))

    out = {
        "longitude": lon,
        "latitude": lat,
        "scale_denominator": scale_denom,
        "epsg": epsg,
    }
    if crs_detection is not None:
        out["crs_detection"] = crs_detection.to_dict()
    return out


def ensure_lng_lat(coord: list[float] | tuple[float, float]) -> list[float]:
    """
    Verrouille [longitude, latitude] pour la France metropolitaine.
    Longitude ∈ [-5.5, 10], latitude ∈ [41, 51.5].
    Si inversion flagrante (a > 35 et b < 15) → swap.
    """
    a = float(coord[0])
    b = float(coord[1])
    if a > 35.0 and b < 15.0:
        a, b = b, a
    # Si hors plages FR, tente un swap de secours
    lon_ok = -5.5 <= a <= 10.0
    lat_ok = 41.0 <= b <= 51.5
    if not lon_ok or not lat_ok:
        lon_ok2 = -5.5 <= b <= 10.0
        lat_ok2 = 41.0 <= a <= 51.5
        if lon_ok2 and lat_ok2:
            a, b = b, a
    return [a, b]


def canonicalize_maplibre_coordinates(
    coords: list[list[float]],
) -> list[list[float]]:
    """
    Force STRICTEMENT :
      [ [lon_min, lat_max],  # TL
        [lon_max, lat_max],  # TR
        [lon_max, lat_min],  # BR
        [lon_min, lat_min] ] # BL
    avec lon en premier (souvent negatif en Gironde) et lat en second (~44.8).
    """
    pts = [ensure_lng_lat(c) for c in coords]
    lons = [p[0] for p in pts]
    lats = [p[1] for p in pts]
    lon_min, lon_max = min(lons), max(lons)
    lat_min, lat_max = min(lats), max(lats)
    out = [
        [lon_min, lat_max],
        [lon_max, lat_max],
        [lon_max, lat_min],
        [lon_min, lat_min],
    ]
    for c in out:
        assert -5.5 <= c[0] <= 10.0, f"longitude hors FR: {c[0]}"
        assert 41.0 <= c[1] <= 51.5, f"latitude hors FR: {c[1]}"
    return out


def maplibre_corners_from_bounds(
    west: float, south: float, east: float, north: float
) -> list[list[float]]:
    """
    Coins MapLibre image source : TL, TR, BR, BL en [longitude, latitude].
    = [ [lon_min, lat_max], [lon_max, lat_max], [lon_max, lat_min], [lon_min, lat_min] ]
    """
    w, s = ensure_lng_lat([west, south])
    e, n = ensure_lng_lat([east, north])
    lon_min, lon_max = min(w, e), max(w, e)
    lat_min, lat_max = min(s, n), max(s, n)
    return canonicalize_maplibre_coordinates(
        [
            [lon_min, lat_max],
            [lon_max, lat_max],
            [lon_max, lat_min],
            [lon_min, lat_min],
        ]
    )


def bounds_from_center_scale(
    lon: float,
    lat: float,
    width_px: int,
    height_px: int,
    scale_denom: float,
    dpi: float,
    offset_east_m: float = 0.0,
    offset_north_m: float = 0.0,
) -> dict:
    """
    Emprise WGS84 centree sur (lon, lat), dimensions issues de l'echelle papier.
    (Fallback legacy — preferer bounds_from_bottom_right_l93 pour Orange.)
    """
    lon, lat = normalize_wgs84_lon_lat(lon, lat)
    mpp = meters_per_pixel_paper(scale_denom, dpi)
    half_w = (width_px * mpp) / 2.0
    half_h = (height_px * mpp) / 2.0
    cx, cy = lonlat_to_mercator(lon, lat)
    cx += float(offset_east_m)
    cy += float(offset_north_m)

    corners_m = {
        "NW": (cx - half_w, cy + half_h),
        "NE": (cx + half_w, cy + half_h),
        "SE": (cx + half_w, cy - half_h),
        "SW": (cx - half_w, cy - half_h),
    }
    corners_wgs = {
        name: mercator_to_lonlat(x, y) for name, (x, y) in corners_m.items()
    }
    west = min(corners_wgs[k][0] for k in corners_wgs)
    east = max(corners_wgs[k][0] for k in corners_wgs)
    south = min(corners_wgs[k][1] for k in corners_wgs)
    north = max(corners_wgs[k][1] for k in corners_wgs)

    ml = maplibre_corners_from_bounds(west, south, east, north)
    center_lon, center_lat = mercator_to_lonlat(cx, cy)

    return {
        "meters_per_pixel": mpp,
        "extent_m": {"width": width_px * mpp, "height": height_px * mpp},
        "center_wgs84": {"longitude": center_lon, "latitude": center_lat},
        "offset_east_m": float(offset_east_m),
        "offset_north_m": float(offset_north_m),
        "bounds_wgs84": {
            "west": west,
            "south": south,
            "east": east,
            "north": north,
        },
        "corners_wgs84": {
            "NW": {"longitude": ml[0][0], "latitude": ml[0][1]},
            "NE": {"longitude": ml[1][0], "latitude": ml[1][1]},
            "SE": {"longitude": ml[2][0], "latitude": ml[2][1]},
            "SW": {"longitude": ml[3][0], "latitude": ml[3][1]},
        },
        "maplibre_coordinates": ml,
    }


def _l93_transformers() -> tuple:
    if Transformer is None:
        raise RuntimeError("pyproj requis pour le calage Lambert 93 (pip install pyproj)")
    to_l93 = Transformer.from_crs("EPSG:4326", "EPSG:2154", always_xy=True)
    to_wgs = Transformer.from_crs("EPSG:2154", "EPSG:4326", always_xy=True)
    return to_l93, to_wgs


def bounds_from_bottom_right_l93(
    lon_br: float,
    lat_br: float,
    width_px: int,
    height_px: int,
    scale_denom: float,
    dpi: float,
    offset_east_m: float = 0.0,
    offset_north_m: float = 0.0,
) -> dict:
    """
    Geometrie rigide Orange (EPSG:2154) ancree sur le coin SE.

      mpp = scale / (DPI * 39.3701)  (= scale * 0.0254 / DPI)
      dx_m = W_crop_px * mpp
      dy_m = H_crop_px * mpp
      (X_se, Y_se) <- GPS SE
      Y_se += offset_north_m   # +9 m : GPS cartouche sous la zone utile
      X_nw = X_se - dx_m
      Y_nw = Y_se + dy_m
    puis 4 coins [[NW],[NE],[SE],[SW]] -> WGS84.
    """
    lon_br, lat_br = normalize_wgs84_lon_lat(lon_br, lat_br)
    mpp = meters_per_pixel_paper(scale_denom, dpi)
    width_m = float(width_px) * mpp
    height_m = float(height_px) * mpp

    to_l93, to_wgs = _l93_transformers()
    x_se, y_se = to_l93.transform(lon_br, lat_br)
    x_se = float(x_se) + float(offset_east_m)
    # Remonte l'ancre Sud : le GPS lu est sous la zone cartographique utile
    y_se = float(y_se) + float(offset_north_m)

    x_nw = x_se - width_m
    y_nw = y_se + height_m
    x_ne, y_ne = x_se, y_nw
    x_sw, y_sw = x_nw, y_se

    def xy_to_ll(x: float, y: float) -> tuple[float, float]:
        lo, la = to_wgs.transform(x, y)
        return float(lo), float(la)

    nw = xy_to_ll(x_nw, y_nw)
    ne = xy_to_ll(x_ne, y_ne)
    se = xy_to_ll(x_se, y_se)
    sw = xy_to_ll(x_sw, y_sw)

    ml = [
        [nw[0], nw[1]],
        [ne[0], ne[1]],
        [se[0], se[1]],
        [sw[0], sw[1]],
    ]
    west = min(c[0] for c in ml)
    east = max(c[0] for c in ml)
    south = min(c[1] for c in ml)
    north = max(c[1] for c in ml)
    cx_m = 0.5 * (x_nw + x_se)
    cy_m = 0.5 * (y_nw + y_se)
    center_lon, center_lat = xy_to_ll(cx_m, cy_m)

    return {
        "meters_per_pixel": mpp,
        "extent_m": {"width": width_m, "height": height_m},
        "center_wgs84": {"longitude": center_lon, "latitude": center_lat},
        "anchor": "bottom_right",
        "anchor_wgs84": {"longitude": lon_br, "latitude": lat_br},
        "anchor_l93": {"x": x_se, "y": y_se},
        "corners_l93": {
            "NW": {"x": x_nw, "y": y_nw},
            "NE": {"x": x_ne, "y": y_ne},
            "SE": {"x": x_se, "y": y_se},
            "SW": {"x": x_sw, "y": y_sw},
        },
        "offset_east_m": float(offset_east_m),
        "offset_north_m": float(offset_north_m),
        "bounds_wgs84": {
            "west": west,
            "south": south,
            "east": east,
            "north": north,
        },
        "corners_wgs84": {
            "NW": {"longitude": ml[0][0], "latitude": ml[0][1]},
            "NE": {"longitude": ml[1][0], "latitude": ml[1][1]},
            "SE": {"longitude": ml[2][0], "latitude": ml[2][1]},
            "SW": {"longitude": ml[3][0], "latitude": ml[3][1]},
        },
        "maplibre_coordinates": ml,
        "projected_crs": "EPSG:2154",
    }


# Offsets manuels optionnels (CLI). Defaut : +9 m Nord (GPS sous la zone utile).
DEFAULT_OFFSET_EAST_M = 0.0
DEFAULT_OFFSET_NORTH_M = 9.0


def estimate_bottom_scale_margin_px(
    gray: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    dpi: float = 300.0,
) -> int:
    """
    Hauteur (px) de la barre d'echelle / bandeau bas sous le trace utile.

    Sur Orange, le GPS BR est le coin SE du dessin, juste au-dessus de cette marge
    (environ 30–45 px @ 300 DPI ≈ 3–4.5 m terrain).
    """
    roi_h = max(1, y1 - y0 + 1)
    # Bornes typiques a 300 DPI, rescalees
    min_m = int(round(30.0 * float(dpi) / 300.0))
    max_m = int(round(45.0 * float(dpi) / 300.0))
    max_m = min(max_m, max(min_m, roi_h // 10))
    min_m = min(min_m, max_m)

    y_from = max(y0, y1 - max_m)
    strip = gray[y_from : y1 + 1, x0 : x1 + 1]
    if strip.size < 10:
        return int(round(40.0 * float(dpi) / 300.0))

    row_white = (strip >= 245).mean(axis=1)
    row_dark = (strip < 70).mean(axis=1)
    # Densite "carte" : ni fond blanc ni simple trait de cadre
    row_ink = ((strip < 220) & (strip > 70)).mean(axis=1)

    margin = 0
    n = len(row_white)
    for i in range(n - 1, -1, -1):
        # Bandeau echelle / fond clair sous le trace
        is_margin = row_white[i] > 0.52 or (
            row_white[i] > 0.38 and row_ink[i] < 0.12 and row_dark[i] < 0.12
        )
        if is_margin:
            margin += 1
            continue
        # Trait horizontal du cadre noir : on s'arrete juste au-dessus
        if row_dark[i] > 0.18:
            break
        # Debut du contenu cartographique dense
        if row_ink[i] > 0.08 or row_white[i] < 0.42:
            break

    if margin < min_m:
        margin = int(round(38.0 * float(dpi) / 300.0))
    return int(np.clip(margin, min_m, max_m))


def crop_frame_center_bias_m(
    page_w: int,
    page_h: int,
    crop_x: int,
    crop_y: int,
    crop_w: int,
    crop_h: int,
    mpp: float,
) -> tuple[float, float]:
    """
    Bias metrique si le cadre utile n'est pas centre sur la page.
    Retourne (east_m, north_m) : +y image = sud = -nord.
    (Legacy — non utilise avec l'ancre Bottom-Right.)
    """
    page_cx = page_w / 2.0
    page_cy = page_h / 2.0
    crop_cx = crop_x + crop_w / 2.0
    crop_cy = crop_y + crop_h / 2.0
    dx_px = crop_cx - page_cx
    dy_px = crop_cy - page_cy
    return float(dx_px * mpp), float(-dy_px * mpp)


def _inset_past_black_border(
    gray: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    max_inset: int = 12,
) -> tuple[int, int, int, int]:
    """Avance chaque bord jusqu'a quitter le trait noir du cadre."""
    h, w = gray.shape[:2]
    x0 = int(np.clip(x0, 0, w - 2))
    y0 = int(np.clip(y0, 0, h - 2))
    x1 = int(np.clip(x1, x0 + 1, w - 1))
    y1 = int(np.clip(y1, y0 + 1, h - 1))

    def col_dark_frac(x: int, ya: int, yb: int) -> float:
        strip = gray[ya : yb + 1, x]
        return float(np.mean(strip < 90))

    def row_dark_frac(y: int, xa: int, xb: int) -> float:
        strip = gray[y, xa : xb + 1]
        return float(np.mean(strip < 90))

    for _ in range(max_inset):
        if x0 + 2 >= x1:
            break
        if col_dark_frac(x0, y0, y1) > 0.35:
            x0 += 1
        else:
            break
    for _ in range(max_inset):
        if x1 - 2 <= x0:
            break
        if col_dark_frac(x1, y0, y1) > 0.35:
            x1 -= 1
        else:
            break
    for _ in range(max_inset):
        if y0 + 2 >= y1:
            break
        if row_dark_frac(y0, x0, x1) > 0.35:
            y0 += 1
        else:
            break
    for _ in range(max_inset):
        if y1 - 2 <= y0:
            break
        if row_dark_frac(y1, x0, x1) > 0.35:
            y1 -= 1
        else:
            break
    return x0, y0, x1, y1


def detect_useful_map_frame(
    img_bgr: np.ndarray,
    dpi: float = 300.0,
) -> tuple[int, int, int, int, int]:
    """
    Cadre interieur utile = grand rectangle noir de dessin, sans marges
    blanches, sans barre d'echelle, sans cartouches.

    Retourne (x, y, w, h, bottom_margin_px) :
      px_top_left     = (x, y)
      px_bottom_right = (x+w-1, y+h-1)  # pile au-dessus du texte GPS
    """
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # 1) Coupe les marges blanches exterieures
    white = gray >= 248
    row_white = white.mean(axis=1)
    col_white = white.mean(axis=0)
    y0 = 0
    while y0 < int(h * 0.20) and row_white[y0] > 0.78:
        y0 += 1
    y1 = h - 1
    while y1 > int(h * 0.75) and row_white[y1] > 0.78:
        y1 -= 1
    x0 = 0
    while x0 < int(w * 0.18) and col_white[x0] > 0.70:
        x0 += 1
    x1 = w - 1
    while x1 > int(w * 0.85) and col_white[x1] > 0.85:
        x1 -= 1

    # 2) Grand rectangle noir (cadre de carte) dans ce ROI
    refined = refine_black_map_frame(gray, x0, y0, x1, y1)
    if refined is not None:
        x0, y0, x1, y1 = refined
    else:
        dark = (gray < 70).astype(np.uint8) * 255
        dark = cv2.morphologyEx(
            dark, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        )
        roi = dark[y0 : y1 + 1, x0 : x1 + 1]
        contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best = None
        best_area = 0
        rh, rw = roi.shape[:2]
        for cnt in contours:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            area = bw * bh
            if area < 0.40 * rw * rh:
                continue
            if bw < 0.60 * rw or bh < 0.55 * rh:
                continue
            if area > best_area:
                best_area = area
                best = (x0 + bx, y0 + by, x0 + bx + bw - 1, y0 + by + bh - 1)
        if best is not None:
            x0, y0, x1, y1 = best

    # 3) Interieur strict : saute le trait noir du cadre
    border_inset = max(2, int(round(3.0 * float(dpi) / 300.0)))
    x0, y0, x1, y1 = _inset_past_black_border(
        gray,
        x0 + border_inset,
        y0 + border_inset,
        x1 - border_inset,
        y1 - border_inset,
        max_inset=max(8, int(round(14.0 * float(dpi) / 300.0))),
    )

    # 4) Exclure barre d'echelle / texte GPS en bas (ancre SE = au-dessus)
    bottom_margin = estimate_bottom_scale_margin_px(gray, x0, y0, x1, y1, dpi=dpi)
    y1 = max(y0 + 10, y1 - bottom_margin)

    bw = max(10, x1 - x0 + 1)
    bh = max(10, y1 - y0 + 1)
    x0 = int(np.clip(x0, 0, w - 10))
    y0 = int(np.clip(y0, 0, h - 10))
    bw = int(min(bw, w - x0))
    bh = int(min(bh, h - y0))
    return x0, y0, bw, bh, int(bottom_margin)


def refine_black_map_frame(
    gray: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
) -> tuple[int, int, int, int] | None:
    """
    Affine (x0,y0,x1,y1) sur le rectangle noir du cadre de dessin.
    Retourne None si detection trop incertaine.
    """
    h, w = gray.shape[:2]
    roi = gray[max(0, y0) : min(h, y1 + 1), max(0, x0) : min(w, x1 + 1)]
    if roi.size < 1000:
        return None
    # Traits de cadre : pixels sombres
    dark = (roi < 80).astype(np.uint8) * 255
    dark = cv2.morphologyEx(
        dark, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    )
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    rh, rw = roi.shape[:2]
    best = None
    best_area = 0
    for cnt in contours:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        area = bw * bh
        # Cadre = grand rectangle couvrant l'essentiel du ROI
        if area < 0.35 * rw * rh:
            continue
        if bw < 0.55 * rw or bh < 0.55 * rh:
            continue
        if area > best_area:
            best_area = area
            best = (bx, by, bw, bh)
    if best is None:
        return None
    bx, by, bw, bh = best
    return (
        int(x0 + bx),
        int(y0 + by),
        int(x0 + bx + bw - 1),
        int(y0 + by + bh - 1),
    )


def extract_network_alpha(
    img_bgr: np.ndarray,
    lum_thr: int = 210,
    sat_keep: float = 0.10,
    sat_boost: float = 1.30,
    dilate: int = 2,
) -> np.ndarray:
    """Isole les traces reseau (couleur / noir) ; fond clair -> Alpha 0."""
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

    is_background = (lum > float(lum_thr)) & (sat < sat_keep)
    alpha = np.where(~is_background, np.uint8(255), np.uint8(0))
    if dilate > 0:
        k = np.ones((dilate, dilate), np.uint8)
        alpha = cv2.dilate(alpha, k, iterations=1)

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * float(sat_boost), 0, 255)
    boosted = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    out = cv2.cvtColor(boosted, cv2.COLOR_BGR2BGRA)
    out[:, :, 3] = alpha
    out[alpha == 0, :3] = 0
    return out


def process_pdf(
    pdf_path: str | Path,
    output_dir: str | Path,
    dpi: int = 300,
    page_num: int = 2,
    offset_east_m: float | None = None,
    offset_north_m: float | None = None,
) -> tuple[Path, Path]:
    pdf_path = Path(pdf_path).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF introuvable : {pdf_path}")

    # Offsets finaux (None -> defaut empirique + bias cadre)
    user_east = offset_east_m
    user_north = offset_north_m

    doc = fitz.open(pdf_path)
    try:
        # Texte complet pour fiche securite (urgence, classe, refs)
        try:
            full_text = read_pdf_text(str(pdf_path), max_pages=None)
            dict_metadata = extract_metadata_from_pdf(str(pdf_path), operator="orange")
        except Exception as exc:
            print(f"  [warn] metadata Orange : {exc}", flush=True)
            full_text = ""
            dict_metadata = {}

        idx = page_num - 1
        if idx < 0 or idx >= doc.page_count:
            raise ValueError(f"Page {page_num} hors limites (1..{doc.page_count})")
        page = doc.load_page(idx)
        text = page.get_text("text") or ""
        if not text and full_text:
            text = full_text
        meta_cartouche = parse_orange_metadata(text)
        print(
            f"  GPS : lon={meta_cartouche['longitude']}, "
            f"lat={meta_cartouche['latitude']}",
            flush=True,
        )
        print(
            f"  Echelle 1:{meta_cartouche['scale_denominator']}  "
            f"EPSG:{meta_cartouche['epsg']}",
            flush=True,
        )

        zoom = dpi / 72.0
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        full = pixmap_to_bgr(pix)
        print(f"  Rendu page : {full.shape[1]}x{full.shape[0]} @ {dpi} DPI", flush=True)

        x, y, bw, bh, bottom_margin_px = detect_useful_map_frame(full, dpi=dpi)
        crop = full[y : y + bh, x : x + bw].copy()
        tl_px = (x, y)
        se_px = (x + bw - 1, y + bh - 1)
        mpp = meters_per_pixel_paper(meta_cartouche["scale_denominator"], dpi)
        bottom_margin_m = float(bottom_margin_px) * mpp
        print(
            f"  Cadre interieur : {bw}x{bh} px  "
            f"TL={tl_px[0]},{tl_px[1]}  BR/SE={se_px[0]},{se_px[1]}",
            flush=True,
        )
        print(
            f"  Marge bas exclue (echelle/GPS) : {bottom_margin_px} px "
            f"(~{bottom_margin_m:.2f} m)",
            flush=True,
        )

        off_e = float(user_east) if user_east is not None else DEFAULT_OFFSET_EAST_M
        off_n = float(user_north) if user_north is not None else DEFAULT_OFFSET_NORTH_M

        # Geometrie rigide uniquement : ancre SE GPS + L93 (pas de recalage cadastre / vision)
        georef_meta = {
            "georef_method": "orange_rigid_se_l93",
            "georef_ok": True,
            "georef_fallback": False,
            "georef_notes": [
                "cadre interieur noir strict (crop sans marge)",
                "GPS cartouche = coin SE du crop",
                f"px_top_left=({tl_px[0]},{tl_px[1]})",
                f"px_bottom_right=({se_px[0]},{se_px[1]})",
                f"W_crop_px={bw} H_crop_px={bh}",
                f"mpp={mpp:.6f} (1:{meta_cartouche['scale_denominator']} @ {dpi} DPI)",
                f"dx_m={bw * mpp:.3f} dy_m={bh * mpp:.3f}",
                f"Y_se += {off_n} m (GPS cartouche sous zone utile)",
            ],
        }
        try:
            g = bounds_from_bottom_right_l93(
                meta_cartouche["longitude"],
                meta_cartouche["latitude"],
                bw,
                bh,
                meta_cartouche["scale_denominator"],
                dpi,
                offset_east_m=off_e,
                offset_north_m=off_n,
            )
            georef_meta.update(
                {
                    "meters_per_pixel": g["meters_per_pixel"],
                    "extent_m": g["extent_m"],
                    "bounds_wgs84": g["bounds_wgs84"],
                    "corners_wgs84": g["corners_wgs84"],
                    "maplibre_coordinates": g["maplibre_coordinates"],
                    "offset_east_m": g["offset_east_m"],
                    "offset_north_m": g["offset_north_m"],
                    "bottom_scale_margin_px": bottom_margin_px,
                    "bottom_scale_margin_m": bottom_margin_m,
                    "center_wgs84_adjusted": g["center_wgs84"],
                    "anchor_wgs84": g["anchor_wgs84"],
                    "anchor_l93": g["anchor_l93"],
                    "corners_l93": g.get("corners_l93"),
                    "projected_crs": g["projected_crs"],
                }
            )
            c = g["center_wgs84"]
            print(
                f"  Georef rigide SE/L93 : GPS SE=("
                f"{meta_cartouche['longitude']:.6f}, "
                f"{meta_cartouche['latitude']:.6f})  "
                f"emprise={g['extent_m']['width']:.1f}x{g['extent_m']['height']:.1f} m  "
                f"centre=({c['longitude']:.6f}, {c['latitude']:.6f})",
                flush=True,
            )
        except Exception as exc:
            print(f"  Georef L93 indisponible ({exc}) -> fallback centre", flush=True)
            g = bounds_from_center_scale(
                meta_cartouche["longitude"],
                meta_cartouche["latitude"],
                bw,
                bh,
                meta_cartouche["scale_denominator"],
                dpi,
                offset_east_m=off_e,
                offset_north_m=off_n,
            )
            georef_meta = {
                "georef_method": "cartouche_center_scale_fallback",
                "georef_fallback": True,
                "georef_ok": False,
                "meters_per_pixel": g["meters_per_pixel"],
                "extent_m": g["extent_m"],
                "bounds_wgs84": g["bounds_wgs84"],
                "corners_wgs84": g["corners_wgs84"],
                "maplibre_coordinates": g["maplibre_coordinates"],
                "offset_east_m": g["offset_east_m"],
                "offset_north_m": g["offset_north_m"],
                "center_wgs84_adjusted": g["center_wgs84"],
                "bottom_scale_margin_px": bottom_margin_px,
                "bottom_scale_margin_m": bottom_margin_m,
            }

        align_info = None
        try:
            from align_cadastre import correlate_orange_to_cadastre

            b0 = georef_meta.get("bounds_wgs84") or {}
            ml0 = georef_meta.get("maplibre_coordinates")
            mpp_align = float(georef_meta.get("meters_per_pixel") or mpp)
            if b0 and mpp_align > 0 and not georef_meta.get("georef_fallback"):
                align_info = correlate_orange_to_cadastre(
                    crop,
                    b0,
                    mpp_align,
                    search_radius_m=30.0,
                    maplibre_coordinates=ml0,
                    debug_dir=str(output_dir),
                )
                if align_info.ok and align_info.bounds_wgs84:
                    georef_meta["bounds_wgs84"] = align_info.bounds_wgs84
                    if align_info.maplibre_coordinates:
                        georef_meta["maplibre_coordinates"] = (
                            align_info.maplibre_coordinates
                        )
                    if align_info.corners_wgs84:
                        georef_meta["corners_wgs84"] = align_info.corners_wgs84
                    # Applique (dx, dy) aussi aux coins L93 si presents
                    cl93 = georef_meta.get("corners_l93")
                    if isinstance(cl93, dict):
                        for key in ("NW", "NE", "SE", "SW"):
                            pt = cl93.get(key)
                            if pt and "x" in pt and "y" in pt:
                                pt["x"] = float(pt["x"]) + float(align_info.dx_m)
                                pt["y"] = float(pt["y"]) + float(align_info.dy_m)
                        georef_meta["corners_l93"] = cl93
                        se_l = cl93.get("SE") or {}
                        if se_l:
                            georef_meta["anchor_l93"] = {
                                "x": float(se_l["x"]),
                                "y": float(se_l["y"]),
                            }
                    georef_meta["offset_east_m"] = float(
                        georef_meta.get("offset_east_m") or 0.0
                    ) + float(align_info.dx_m)
                    georef_meta["offset_north_m"] = float(
                        georef_meta.get("offset_north_m") or 0.0
                    ) + float(align_info.dy_m)
                    georef_meta["align_response"] = align_info.response
                    georef_meta["georef_method"] = (
                        f"{georef_meta.get('georef_method', 'orange')}"
                        f"+{align_info.method}"
                    )
                    # Centre L93 / WGS84 mis a jour
                    b2 = align_info.bounds_wgs84
                    georef_meta["center_wgs84_adjusted"] = {
                        "longitude": 0.5
                        * (float(b2["west"]) + float(b2["east"])),
                        "latitude": 0.5
                        * (float(b2["south"]) + float(b2["north"])),
                    }
                    notes = list(georef_meta.get("georef_notes") or [])
                    notes.append(
                        f"cadastre_corr dx={align_info.dx_m:+.2f}m "
                        f"dy={align_info.dy_m:+.2f}m "
                        f"score={align_info.response:.3f}"
                    )
                    georef_meta["georef_notes"] = notes
                    print(
                        f"  Recalage automatique Orange: "
                        f"dx={align_info.dx_m:+.1f} m, "
                        f"dy={align_info.dy_m:+.1f} m "
                        f"(score: {align_info.response:.2f})",
                        flush=True,
                    )
                else:
                    print(
                        f"  Recalage automatique Orange: ignore "
                        f"({getattr(align_info, 'method', '?')})"
                        + (
                            f" — {align_info.notes[-1]}"
                            if align_info and align_info.notes
                            else ""
                        ),
                        flush=True,
                    )
            else:
                print(
                    "  Recalage automatique Orange: skip (emprise absente)",
                    flush=True,
                )
        except Exception as exc:
            print(f"  Recalage automatique Orange: erreur ({exc})", flush=True)
            align_info = None

        print("  Emprise WGS84 :", georef_meta.get("bounds_wgs84"), flush=True)

        b = georef_meta.get("bounds_wgs84") or {}
        if b:
            c_adj = georef_meta.get("center_wgs84_adjusted") or {}
            if not c_adj:
                georef_meta["center_wgs84_adjusted"] = {
                    "longitude": 0.5 * (float(b["west"]) + float(b["east"])),
                    "latitude": 0.5 * (float(b["south"]) + float(b["north"])),
                }
                c_adj = georef_meta["center_wgs84_adjusted"]
            print(
                f"  Centre calage WGS84 : lon={c_adj['longitude']:.6f}, "
                f"lat={c_adj['latitude']:.6f}  "
                f"(ancre SE lon={meta_cartouche['longitude']:.6f}, "
                f"lat={meta_cartouche['latitude']:.6f})",
                flush=True,
            )
            print(
                f"  Echelle / mpp : 1:{meta_cartouche['scale_denominator']}  "
                f"mpp={float(georef_meta.get('meters_per_pixel') or mpp):.5f} m/px  "
                f"emprise~{float((georef_meta.get('extent_m') or {}).get('width') or 0):.0f}x"
                f"{float((georef_meta.get('extent_m') or {}).get('height') or 0):.0f} m",
                flush=True,
            )

        print(
            f"  GPS ancre SE : lon={meta_cartouche['longitude']:.6f}, "
            f"lat={meta_cartouche['latitude']:.6f}",
            flush=True,
        )

        # Nettoyage legende/QR sur BGR (fond blanc encore present), puis Alpha reseau
        clean_info = None
        try:
            from clean_overlays import (
                apply_legend_mask,
                build_legend_mask,
                imwrite_unicode as clean_imwrite,
                render_debug_mask,
            )

            legend_mask, clean_info = build_legend_mask(crop, operator="orange")
            crop_for_alpha = crop
            if legend_mask is not None and np.any(legend_mask):
                masked_bgr = apply_legend_mask(
                    crop, legend_mask, fill_rgb_white=True
                )
                crop_for_alpha = masked_bgr[:, :, :3]
            rgba = extract_network_alpha(crop_for_alpha)
            if legend_mask is not None and np.any(legend_mask):
                rgba = apply_legend_mask(rgba, legend_mask, fill_rgb_white=False)
                # Debug mask (zones Alpha=0)
                try:
                    dbg = render_debug_mask(crop, legend_mask)
                    dbg_path = output_dir / "debug_mask_orange.png"
                    if clean_imwrite(dbg_path, dbg):
                        clean_info.debug_mask = dbg_path.name
                except Exception:
                    pass
            print(
                f"  Clean overlays : {clean_info.pixels_masked} px masques "
                f"({len(clean_info.boxes)} zones)",
                flush=True,
            )
        except Exception as exc:
            print(f"  [warn] clean_overlays : {exc}", flush=True)
            rgba = extract_network_alpha(crop)

        ink = int(np.count_nonzero(rgba[:, :, 3]))
        print(f"  Pixels reseau Orange : {ink}", flush=True)

        out_png = output_dir / "orange_plan.png"
        out_json = output_dir / "orange_plan.json"
        if not imwrite_unicode(out_png, rgba):
            raise RuntimeError(f"Echec ecriture {out_png}")

        meta = {
            "source": pdf_path.name,
            "source_path": str(pdf_path),
            "operator": "ORANGE",
            "page_source": page_num,
            "dpi": dpi,
            "page_rotation": int(page.rotation),
            "page_size_pt": {"width": float(page.rect.width), "height": float(page.rect.height)},
            "image_full_px": {"width": int(full.shape[1]), "height": int(full.shape[0])},
            "crop_px": {"x": x, "y": y, "w": bw, "h": bh},
            "image_size_px": {"width": int(rgba.shape[1]), "height": int(rgba.shape[0])},
            "crs_source": f"EPSG:{meta_cartouche['epsg']}",
            "crs_output": "EPSG:4326",
            "crs_detection": meta_cartouche.get("crs_detection"),
            "center_wgs84": {
                "longitude": meta_cartouche["longitude"],
                "latitude": meta_cartouche["latitude"],
                "role": "bottom_right_anchor",
            },
            "center_wgs84_adjusted": georef_meta.get("center_wgs84_adjusted"),
            "anchor_wgs84": georef_meta.get("anchor_wgs84")
            or {
                "longitude": meta_cartouche["longitude"],
                "latitude": meta_cartouche["latitude"],
            },
            "anchor_l93": georef_meta.get("anchor_l93"),
            "corners_l93": georef_meta.get("corners_l93"),
            "anchor_pixel_tl": {"x": int(tl_px[0]), "y": int(tl_px[1])},
            "anchor_pixel_se": {"x": int(se_px[0]), "y": int(se_px[1])},
            "bottom_scale_margin_px": int(
                georef_meta.get("bottom_scale_margin_px", bottom_margin_px)
            ),
            "bottom_scale_margin_m": float(
                georef_meta.get("bottom_scale_margin_m", bottom_margin_m)
            ),
            "offset_east_m": georef_meta.get("offset_east_m", off_e),
            "offset_north_m": georef_meta.get("offset_north_m", off_n),
            "offset_defaults": {
                "east_m": DEFAULT_OFFSET_EAST_M,
                "north_m": DEFAULT_OFFSET_NORTH_M,
            },
            "align_cadastre": align_info.to_dict() if align_info else None,
            "align_response": georef_meta.get("align_response"),
            "scale_denominator": meta_cartouche["scale_denominator"],
            "meters_per_pixel": georef_meta.get("meters_per_pixel"),
            "extent_m": georef_meta.get("extent_m"),
            "bounds_wgs84": georef_meta.get("bounds_wgs84"),
            "corners_wgs84": georef_meta.get("corners_wgs84"),
            "projected_crs": georef_meta.get("projected_crs", "EPSG:2154"),
            "maplibre_coordinates": (
                georef_meta.get("maplibre_coordinates")
                if str(georef_meta.get("georef_method") or "").startswith("orange_")
                else canonicalize_maplibre_coordinates(
                    georef_meta.get("maplibre_coordinates")
                    or maplibre_corners_from_bounds(
                        float((georef_meta.get("bounds_wgs84") or {}).get("west", meta_cartouche["longitude"])),
                        float((georef_meta.get("bounds_wgs84") or {}).get("south", meta_cartouche["latitude"])),
                        float((georef_meta.get("bounds_wgs84") or {}).get("east", meta_cartouche["longitude"])),
                        float((georef_meta.get("bounds_wgs84") or {}).get("north", meta_cartouche["latitude"])),
                    )
                )
            ),
            "georef_method": georef_meta.get("georef_method"),
            "georef_ok": georef_meta.get("georef_ok", True),
            "georef_fallback": georef_meta.get("georef_fallback", False),
            "georef_notes": georef_meta.get("georef_notes"),
            "clean_overlays": clean_info.to_dict() if clean_info else None,
            "metadata": dict_metadata,
            "alpha_extract": {
                "lum_thr": 210,
                "dilate_kernel": [2, 2],
                "sat_boost": 1.30,
            },
        }
        out_json.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if dict_metadata:
            print(
                f"  Metadata DICT : urgence={dict_metadata.get('urgence_tel')}  "
                f"classe={dict_metadata.get('classe_precision')}  "
                f"ref={dict_metadata.get('reference')}",
                flush=True,
            )
        return out_png, out_json
    finally:
        doc.close()


def main(argv=None) -> int:
    root = Path(__file__).resolve().parent.parent
    default_pdf = root / "2026011000029D_Reponse_ORANGE-B2---AQUITAINE_467764694.pdf"
    parser = argparse.ArgumentParser(
        description="Extrait le plan Orange (page 2) + emprise WGS84 + Alpha."
    )
    parser.add_argument("pdf", nargs="?", type=Path, default=None)
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=root / "export",
    )
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--page", type=int, default=2, help="Numero de page 1-based")
    parser.add_argument(
        "--offset-east",
        type=float,
        default=None,
        help="Ajustement fin Est (m). Defaut 0.",
    )
    parser.add_argument(
        "--offset-north",
        type=float,
        default=None,
        help="Ajustement fin Nord (m). Defaut +9 (GPS sous zone utile).",
    )
    args = parser.parse_args(argv)

    pdf_path = args.pdf
    if pdf_path is None:
        candidates = [
            default_pdf,
            Path(
                r"C:\Users\Maël\Desktop\DICT_Plan\Test\DICT BOULIAC"
                r"\2026011000029D_Reponse_ORANGE-B2---AQUITAINE_467764694.pdf"
            ),
        ]
        pdf_path = next((p for p in candidates if p.is_file()), None)
        if pdf_path is None:
            print(
                "PDF Orange introuvable. Passez le chemin en argument.\n"
                "Exemple : py parse_orange.py "
                "\"...\\2026011000029D_Reponse_ORANGE-B2---AQUITAINE_467764694.pdf\"",
                file=sys.stderr,
            )
            return 1

    pdf_path = pdf_path.resolve()
    if not pdf_path.is_file():
        print(f"Fichier introuvable : {pdf_path}", file=sys.stderr)
        return 1

    print(f"--- Extraction Orange : {pdf_path.name} ---", flush=True)
    try:
        png, js = process_pdf(
            pdf_path,
            args.output.resolve(),
            dpi=args.dpi,
            page_num=args.page,
            offset_east_m=args.offset_east,
            offset_north_m=args.offset_north,
        )
    except Exception as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 1

    print(f"\n  PNG  : {png}", flush=True)
    print(f"  JSON : {js}", flush=True)
    print("--- Termine ---", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
