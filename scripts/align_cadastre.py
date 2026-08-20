#!/usr/bin/env python3
"""
Calage automatique d'un plan DICT vectoriel (sans GCP) sur le cadastre IGN.

Pipeline :
  1. Extraire le masque des limites parcellaires / batis du fond de plan
  2. Telecharger les parcelles via API Carto IGN (apicarto.ign.fr)
  3. Rasteriser les contours cadastraux dans le meme referentiel pixel
  4. Estimer (dx, dy) par distance de Chamfer (grille de seeds) ;
     raffinement optionnel phaseCorrelate / WMS matchTemplate
  5. Appliquer la translation aux 4 coins MapLibre

Usage :
  from align_cadastre import align_plan_to_cadastre
  result = align_plan_to_cadastre(plan_bgr, bounds_wgs84, meters_per_pixel)
"""

from __future__ import annotations

import json
import math
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

CADASTRE_API = "https://apicarto.ign.fr/api/cadastre/parcelle"
CADASTRE_WMS = (
    "https://data.geopf.fr/wms-r/wms"
    "?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap"
    "&LAYERS=CADASTRALPARCELS.PARCELLAIRE_EXPRESS"
    "&STYLES=&FORMAT=image/png&CRS=EPSG:3857"
)
EARTH_RADIUS = 6378137.0
MAX_LAT = 85.05112878
USER_AGENT = "dict-merger/align-cadastre"


@dataclass
class AlignResult:
    ok: bool
    method: str
    dx_m: float = 0.0
    dy_m: float = 0.0  # nord positif
    scale_x: float = 1.0
    scale_y: float = 1.0
    rotation_deg: float = 0.0
    response: float = 0.0
    parcel_count: int = 0
    bounds_wgs84: dict | None = None
    maplibre_coordinates: list | None = None
    corners_wgs84: dict | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def lonlat_to_mercator(lon: float, lat: float) -> tuple[float, float]:
    lat = max(min(lat, MAX_LAT), -MAX_LAT)
    x = math.radians(lon) * EARTH_RADIUS
    y = math.log(math.tan(math.pi / 4 + math.radians(lat) / 2)) * EARTH_RADIUS
    return x, y


def mercator_to_lonlat(x: float, y: float) -> tuple[float, float]:
    lon = math.degrees(x / EARTH_RADIUS)
    lat = math.degrees(2 * math.atan(math.exp(y / EARTH_RADIUS)) - math.pi / 2)
    return lon, lat


def ensure_lng_lat(coord: list[float] | tuple[float, float]) -> list[float]:
    """Verrouille [longitude, latitude] FR metropolitaine."""
    a = float(coord[0])
    b = float(coord[1])
    if a > 35.0 and b < 15.0:
        a, b = b, a
    lon_ok = -5.5 <= a <= 10.0
    lat_ok = 41.0 <= b <= 51.5
    if not lon_ok or not lat_ok:
        if (-5.5 <= b <= 10.0) and (41.0 <= a <= 51.5):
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


def shift_bounds(bounds: dict, east_m: float, north_m: float) -> dict:
    cx = 0.5 * (float(bounds["west"]) + float(bounds["east"]))
    cy = 0.5 * (float(bounds["south"]) + float(bounds["north"]))
    mx, my = lonlat_to_mercator(cx, cy)
    half_w = 0.5 * (
        lonlat_to_mercator(float(bounds["east"]), cy)[0]
        - lonlat_to_mercator(float(bounds["west"]), cy)[0]
    )
    half_h = 0.5 * (
        lonlat_to_mercator(cx, float(bounds["north"]))[1]
        - lonlat_to_mercator(cx, float(bounds["south"]))[1]
    )
    mx2, my2 = mx + east_m, my + north_m
    nw = mercator_to_lonlat(mx2 - half_w, my2 + half_h)
    ne = mercator_to_lonlat(mx2 + half_w, my2 + half_h)
    se = mercator_to_lonlat(mx2 + half_w, my2 - half_h)
    sw = mercator_to_lonlat(mx2 - half_w, my2 - half_h)
    return {
        "west": min(nw[0], sw[0]),
        "east": max(ne[0], se[0]),
        "south": min(sw[1], se[1]),
        "north": max(nw[1], ne[1]),
    }


def scale_bounds(bounds: dict, scale_x: float, scale_y: float) -> dict:
    """Agrandit / reduit l'emprise autour du centre (Mercator)."""
    sx = float(scale_x)
    sy = float(scale_y)
    if abs(sx - 1.0) < 1e-9 and abs(sy - 1.0) < 1e-9:
        return dict(bounds)
    cx = 0.5 * (float(bounds["west"]) + float(bounds["east"]))
    cy = 0.5 * (float(bounds["south"]) + float(bounds["north"]))
    mx, my = lonlat_to_mercator(cx, cy)
    half_w = 0.5 * (
        lonlat_to_mercator(float(bounds["east"]), cy)[0]
        - lonlat_to_mercator(float(bounds["west"]), cy)[0]
    )
    half_h = 0.5 * (
        lonlat_to_mercator(cx, float(bounds["north"]))[1]
        - lonlat_to_mercator(cx, float(bounds["south"]))[1]
    )
    half_w *= sx
    half_h *= sy
    nw = mercator_to_lonlat(mx - half_w, my + half_h)
    ne = mercator_to_lonlat(mx + half_w, my + half_h)
    se = mercator_to_lonlat(mx + half_w, my - half_h)
    sw = mercator_to_lonlat(mx - half_w, my - half_h)
    return {
        "west": min(nw[0], sw[0]),
        "east": max(ne[0], se[0]),
        "south": min(sw[1], se[1]),
        "north": max(nw[1], ne[1]),
    }


def shift_maplibre_coordinates(
    coords: list[list[float]], east_m: float, north_m: float
) -> list[list[float]]:
    out: list[list[float]] = []
    for lon, lat in coords:
        mx, my = lonlat_to_mercator(float(lon), float(lat))
        lo, la = mercator_to_lonlat(mx + east_m, my + north_m)
        out.append(ensure_lng_lat([lo, la]))
    return out


def scale_maplibre_about_center(
    coords: list[list[float]], scale_x: float, scale_y: float
) -> list[list[float]]:
    sx, sy = float(scale_x), float(scale_y)
    if abs(sx - 1.0) < 1e-9 and abs(sy - 1.0) < 1e-9:
        return [ensure_lng_lat(c) for c in coords]
    merc = [lonlat_to_mercator(float(c[0]), float(c[1])) for c in coords]
    cx = sum(p[0] for p in merc) / len(merc)
    cy = sum(p[1] for p in merc) / len(merc)
    out: list[list[float]] = []
    for x, y in merc:
        lo, la = mercator_to_lonlat(cx + (x - cx) * sx, cy + (y - cy) * sy)
        out.append(ensure_lng_lat([lo, la]))
    return out


def corners_dict_from_maplibre(ml: list[list[float]]) -> dict:
    return {
        "NW": {"longitude": ml[0][0], "latitude": ml[0][1]},
        "NE": {"longitude": ml[1][0], "latitude": ml[1][1]},
        "SE": {"longitude": ml[2][0], "latitude": ml[2][1]},
        "SW": {"longitude": ml[3][0], "latitude": ml[3][1]},
    }


def bounds_from_maplibre(ml: list[list[float]]) -> dict:
    lons = [c[0] for c in ml]
    lats = [c[1] for c in ml]
    return {
        "west": min(lons),
        "east": max(lons),
        "south": min(lats),
        "north": max(lats),
    }


def rotate_bounds_about_center(bounds: dict, rotation_deg: float) -> dict:
    if abs(rotation_deg) < 1e-6:
        return dict(bounds)
    cx = 0.5 * (float(bounds["west"]) + float(bounds["east"]))
    cy = 0.5 * (float(bounds["south"]) + float(bounds["north"]))
    mx, my = lonlat_to_mercator(cx, cy)
    corners = [
        lonlat_to_mercator(float(bounds["west"]), float(bounds["north"])),
        lonlat_to_mercator(float(bounds["east"]), float(bounds["north"])),
        lonlat_to_mercator(float(bounds["east"]), float(bounds["south"])),
        lonlat_to_mercator(float(bounds["west"]), float(bounds["south"])),
    ]
    rad = math.radians(rotation_deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    rotated = []
    for x, y in corners:
        dx, dy = x - mx, y - my
        rx = dx * cos_a + dy * sin_a
        ry = -dx * sin_a + dy * cos_a
        rotated.append(mercator_to_lonlat(mx + rx, my + ry))
    lons = [p[0] for p in rotated]
    lats = [p[1] for p in rotated]
    return {
        "west": min(lons),
        "east": max(lons),
        "south": min(lats),
        "north": max(lats),
    }


def extract_cadastral_edge_mask(plan_bgr: np.ndarray) -> np.ndarray:
    """Masque des limites / batis (ignore reseaux colores + legende TL)."""
    if plan_bgr.ndim == 2:
        bgr = cv2.cvtColor(plan_bgr, cv2.COLOR_GRAY2BGR)
    elif plan_bgr.shape[2] == 4:
        bgr = cv2.cvtColor(plan_bgr, cv2.COLOR_BGRA2BGR)
    else:
        bgr = plan_bgr

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]

    # Encre sombre peu saturee = traits cadastraux (pas Orange/fibre)
    ink = ((gray < 185) & (sat < 35)).astype(np.uint8) * 255
    buildings = ((gray > 155) & (gray < 240) & (sat < 30)).astype(np.uint8) * 255
    buildings = cv2.morphologyEx(
        buildings,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    )
    b_edges = cv2.morphologyEx(
        buildings,
        cv2.MORPH_GRADIENT,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )
    # Pas de Canny brut : trop de bruit (voirie / texture) → faux pics d'alignement
    mask = cv2.bitwise_or(ink, b_edges)
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)),
    )
    mask = cv2.dilate(
        mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1
    )
    h, w = mask.shape
    mask[: int(0.20 * h), : int(0.22 * w)] = 0
    return mask.astype(np.float32)


def extract_orange_structure_mask(plan_bgr: np.ndarray) -> np.ndarray:
    """
    Masque structurel Orange : limites parcellaires + voirie.

    Sur fond clair : traits sombres (cadastre) + corridors de voirie
    (bandes tres claires / blanches bordées de noir). Sur fond sombre :
    lignes blanches de voirie/parcelle.
    """
    if plan_bgr.ndim == 2:
        bgr = cv2.cvtColor(plan_bgr, cv2.COLOR_GRAY2BGR)
    elif plan_bgr.shape[2] == 4:
        bgr = cv2.cvtColor(plan_bgr, cv2.COLOR_BGRA2BGR)
    else:
        bgr = plan_bgr

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32)
    h, w = gray.shape
    mean_lum = float(np.mean(gray))

    # Reseaux colores (Orange / fibre) : exclus du masque de calage
    color = (sat > 45) & (gray < 250)

    if mean_lum >= 200:
        # Fond blanc : encre cadastrale + contours batis / ilots
        ink = ((gray < 175) & (sat < 40) & (~color)).astype(np.uint8) * 255
        # Voirie = corridors clairs allonges (fermeture puis squelette leger)
        bright = ((gray > 245) & (sat < 25)).astype(np.uint8) * 255
        bright = cv2.morphologyEx(
            bright,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        )
        road_edge = cv2.morphologyEx(
            bright,
            cv2.MORPH_GRADIENT,
            cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        )
        # Traits gris moyen (limites de voirie ponctuees)
        mid = ((gray > 90) & (gray < 210) & (sat < 35) & (~color)).astype(np.uint8) * 255
        mid = cv2.morphologyEx(
            mid, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        )
        mask = cv2.bitwise_or(ink, road_edge)
        mask = cv2.bitwise_or(mask, mid)
    else:
        # Fond sombre : lignes blanches de voirie / parcelle
        white = ((gray > 200) & (sat < 45) & (~color)).astype(np.uint8) * 255
        white = cv2.morphologyEx(
            white,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        )
        mask = cv2.morphologyEx(
            white,
            cv2.MORPH_GRADIENT,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        )
        ink = ((gray < 80) & (sat < 40)).astype(np.uint8) * 255
        mask = cv2.bitwise_or(mask, ink)

    mask = cv2.dilate(
        mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1
    )
    # Legende / cartouche TL + bas (barre d'echelle)
    mask[: int(0.18 * h), : int(0.24 * w)] = 0
    mask[int(0.92 * h) :, :] = 0
    return mask.astype(np.float32)


def _iter_rings(geom: dict) -> list[list[list[float]]]:
    gtype = geom.get("type")
    coords = geom.get("coordinates") or []
    if gtype == "Polygon":
        return coords
    if gtype == "MultiPolygon":
        rings: list[list[list[float]]] = []
        for poly in coords:
            rings.extend(poly)
        return rings
    return []


def rasterize_cadastre_edges(
    feature_collection: dict,
    bounds: dict,
    width: int,
    height: int,
    filled: bool = True,
) -> np.ndarray:
    west = float(bounds["west"])
    south = float(bounds["south"])
    east = float(bounds["east"])
    north = float(bounds["north"])
    canvas = np.zeros((height, width), dtype=np.uint8)

    def lonlat_to_px(lon: float, lat: float) -> tuple[int, int]:
        u = (lon - west) / max(1e-15, east - west) * (width - 1)
        v = (north - lat) / max(1e-15, north - south) * (height - 1)
        return int(round(u)), int(round(v))

    for feat in feature_collection.get("features") or []:
        geom = feat.get("geometry") or {}
        for ring in _iter_rings(geom):
            if len(ring) < 2:
                continue
            pts = [[*lonlat_to_px(float(lon), float(lat))] for lon, lat in ring]
            arr = np.asarray(pts, dtype=np.int32).reshape(-1, 1, 2)
            if filled:
                cv2.fillPoly(canvas, [arr], 255)
            else:
                cv2.polylines(canvas, [arr], True, 255, 2)

    if filled:
        canvas = cv2.morphologyEx(
            canvas,
            cv2.MORPH_GRADIENT,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        )
    canvas = cv2.dilate(
        canvas, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1
    )
    return canvas.astype(np.float32)


def fetch_cadastre_parcels(
    bounds: dict,
    pad_frac: float = 0.35,
    pad_m: float | None = None,
    timeout_s: float = 45.0,
) -> dict:
    west, south = float(bounds["west"]), float(bounds["south"])
    east, north = float(bounds["east"]), float(bounds["north"])
    dx = (east - west) * pad_frac
    dy = (north - south) * pad_frac
    w0, s0 = west - dx, south - dy
    e0, n0 = east + dx, north + dy
    if pad_m is not None and pad_m > 0:
        cx = 0.5 * (west + east)
        cy = 0.5 * (south + north)
        mx, my = lonlat_to_mercator(cx, cy)
        half = float(pad_m)
        sw = mercator_to_lonlat(mx - half, my - half)
        ne = mercator_to_lonlat(mx + half, my + half)
        w0, s0 = min(w0, sw[0]), min(s0, sw[1])
        e0, n0 = max(e0, ne[0]), max(n0, ne[1])
    poly = {
        "type": "Polygon",
        "coordinates": [
            [
                [w0, s0],
                [e0, s0],
                [e0, n0],
                [w0, n0],
                [w0, s0],
            ]
        ],
    }
    qs = urllib.parse.urlencode({"geom": json.dumps(poly, separators=(",", ":"))})
    url = f"{CADASTRE_API}?{qs}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if data.get("type") != "FeatureCollection":
        raise RuntimeError(f"Reponse cadastre inattendue : {data.get('type')}")
    return data


def _downscale(mask: np.ndarray, max_side: int = 600) -> tuple[np.ndarray, float]:
    h, w = mask.shape[:2]
    scale = 1.0
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        mask = cv2.resize(
            mask,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_AREA,
        )
    return mask, scale


def search_alignment_chamfer(
    plan_mask: np.ndarray,
    feature_collection: dict,
    bounds: dict,
    meters_per_pixel: float,
    seed_radius_m: float = 180.0,
    seed_step_m: float = 10.0,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
) -> tuple[float, float, float, float, float]:
    """
    Retourne (dx_px, dy_px, rot, score, cost_best).
    dx>0 = est, dy>0 = sud (pixels plan).

    Score = Dice (chevauchement arêtes plan ∩ cadastre IGN).
    Mode fin (rayon <= 40 m) : raster cadastre unique + decalage pixel.
    """
    plan_s, _ = _downscale(plan_mask, 500)
    plan_bin = (plan_s > 0).astype(np.uint8)
    plan_n = int(np.count_nonzero(plan_bin))
    if plan_n < 80:
        return 0.0, 0.0, 0.0, 0.0, 99.0

    inv = (plan_bin <= 0).astype(np.uint8) * 255
    dt = cv2.distanceTransform(inv, cv2.DIST_L2, 5)
    base_bounds = scale_bounds(bounds, scale_x, scale_y)
    ph, pw = plan_s.shape[:2]

    # Raster unique elargi (rapide pour micro-recalage)
    use_fast = float(seed_radius_m) <= 40.0 and abs(scale_x - 1.0) < 0.05 and abs(
        scale_y - 1.0
    ) < 0.05
    cad_pad = None
    pad_px = 0
    if use_fast:
        pad_m = float(seed_radius_m) + 8.0
        pad_px = int(math.ceil(pad_m / max(meters_per_pixel, 1e-6)))
        # Emprise elargie en lon/lat via mercator
        cx = 0.5 * (float(base_bounds["west"]) + float(base_bounds["east"]))
        cy = 0.5 * (float(base_bounds["south"]) + float(base_bounds["north"]))
        mx, my = lonlat_to_mercator(cx, cy)
        half_w = 0.5 * (
            lonlat_to_mercator(float(base_bounds["east"]), cy)[0]
            - lonlat_to_mercator(float(base_bounds["west"]), cy)[0]
        )
        half_h = 0.5 * (
            lonlat_to_mercator(cx, float(base_bounds["north"]))[1]
            - lonlat_to_mercator(cx, float(base_bounds["south"]))[1]
        )
        pad_m_xy = pad_px * (2.0 * half_w / max(pw - 1, 1))
        pad_m_yy = pad_px * (2.0 * half_h / max(ph - 1, 1))
        big = {
            "west": mercator_to_lonlat(mx - half_w - pad_m_xy, my)[0],
            "east": mercator_to_lonlat(mx + half_w + pad_m_xy, my)[0],
            "south": mercator_to_lonlat(mx, my - half_h - pad_m_yy)[1],
            "north": mercator_to_lonlat(mx, my + half_h + pad_m_yy)[1],
        }
        cad_pad = rasterize_cadastre_edges(
            feature_collection, big, pw + 2 * pad_px, ph + 2 * pad_px, True
        )

    def eval_shift(se: float, sn: float) -> tuple[float, float] | None:
        """Retourne (dice, chamfer_cost) ou None."""
        if cad_pad is not None:
            # se>0 (est) : le cadastre reference doit glisser vers l'ouest en pixels
            # pour coincider avec le plan fixe → crop x0 plus a droite
            dx = int(round(se / meters_per_pixel))
            dy = int(round(-sn / meters_per_pixel))  # nord>0 → haut image
            x0 = pad_px + dx
            y0 = pad_px + dy
            x1, y1 = x0 + pw, y0 + ph
            if x0 < 0 or y0 < 0 or x1 > cad_pad.shape[1] or y1 > cad_pad.shape[0]:
                return None
            cad = cad_pad[y0:y1, x0:x1]
        else:
            sb = shift_bounds(base_bounds, float(se), float(sn))
            cad = rasterize_cadastre_edges(
                feature_collection, sb, pw, ph, True
            )
        cad_bin = cad > 0
        cad_n = int(np.count_nonzero(cad_bin))
        if cad_n < 40:
            return None
        inter = int(np.count_nonzero(plan_bin.astype(bool) & cad_bin))
        if inter < 30:
            return None
        dice = (2.0 * inter) / float(plan_n + cad_n)
        cost = float(dt[cad_bin].mean())
        return dice, cost

    best_dice = -1.0
    best_cost = 1e9
    best_se, best_sn = 0.0, 0.0

    seeds = np.arange(-seed_radius_m, seed_radius_m + 1e-9, seed_step_m)
    for se in seeds:
        for sn in seeds:
            ev = eval_shift(float(se), float(sn))
            if ev is None:
                continue
            dice, cost = ev
            if dice > best_dice + 1e-6 or (
                abs(dice - best_dice) <= 1e-6 and cost < best_cost
            ):
                best_dice = dice
                best_cost = cost
                best_se, best_sn = float(se), float(sn)

    mid_r = max(seed_step_m * 2.0, min(25.0, seed_radius_m))
    mid_step = min(5.0, max(1.0, seed_step_m / 2.0))
    for se in np.arange(best_se - mid_r, best_se + mid_r + 1e-9, mid_step):
        for sn in np.arange(best_sn - mid_r, best_sn + mid_r + 1e-9, mid_step):
            if abs(se) > seed_radius_m + 5 or abs(sn) > seed_radius_m + 5:
                continue
            ev = eval_shift(float(se), float(sn))
            if ev is None:
                continue
            dice, cost = ev
            if dice > best_dice + 1e-6 or (
                abs(dice - best_dice) <= 1e-6 and cost < best_cost
            ):
                best_dice = dice
                best_cost = cost
                best_se, best_sn = float(se), float(sn)

    fine_steps = (-5.0, -2.5, -1.25, -0.5, 0.0, 0.5, 1.25, 2.5, 5.0)
    if float(seed_radius_m) <= 40.0:
        fine_steps = (-2.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0)
    for dse in fine_steps:
        for dsn in fine_steps:
            se, sn = best_se + dse, best_sn + dsn
            if abs(se) > seed_radius_m + 6 or abs(sn) > seed_radius_m + 6:
                continue
            ev = eval_shift(se, sn)
            if ev is None:
                continue
            dice, cost = ev
            if dice > best_dice + 1e-6 or (
                abs(dice - best_dice) <= 1e-6 and cost < best_cost
            ):
                best_dice = dice
                best_cost = cost
                best_se, best_sn = se, sn

    dx_px = best_se / meters_per_pixel
    dy_px = -best_sn / meters_per_pixel
    score = float(best_dice)
    cost_out = float(1.0 - best_dice) if best_dice >= 0 else 99.0
    return dx_px, dy_px, 0.0, score, cost_out


def refine_phase_correlate(
    plan_mask: np.ndarray,
    feature_collection: dict,
    bounds: dict,
    meters_per_pixel: float,
    east_m: float,
    north_m: float,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
) -> tuple[float, float, float]:
    """
    Raffine (east_m, north_m) via phaseCorrelate OpenCV.
    Retourne (east_m, north_m, response).
    """
    plan_s, scale = _downscale(plan_mask, 700)
    h, w = plan_s.shape[:2]
    sb = shift_bounds(scale_bounds(bounds, scale_x, scale_y), east_m, north_m)
    cad = rasterize_cadastre_edges(feature_collection, sb, w, h, True)
    a = plan_s.astype(np.float64)
    b = cad.astype(np.float64)
    if float(a.max()) < 1 or float(b.max()) < 1:
        return east_m, north_m, 0.0
    a = a / max(1.0, float(a.max()))
    b = b / max(1.0, float(b.max()))
    # Hann window pour limiter les effets de bord
    win = cv2.createHanningWindow((w, h), cv2.CV_64F)
    shift, resp = cv2.phaseCorrelate(a * win, b * win)
    # shift = (dx, dy) pour amener b vers a ; dx>0 = cadastre trop a gauche
    # → il faut translater le georef plan vers l'est de dx*mpp_scaled
    mpp_s = meters_per_pixel / max(scale, 1e-9)
    d_east = float(shift[0]) * mpp_s
    d_north = -float(shift[1]) * mpp_s
    # Garde-fou : phaseCorrelate ne doit corriger que quelques metres
    if abs(d_east) > 8.0 or abs(d_north) > 8.0 or float(resp) < 0.05:
        return east_m, north_m, float(resp)
    return east_m + d_east, north_m + d_north, float(resp)


def search_alignment_with_scale(
    plan_mask: np.ndarray,
    feature_collection: dict,
    bounds: dict,
    meters_per_pixel: float,
    seed_radius_m: float = 12.0,
    seed_step_m: float = 1.5,
    scale_range: float = 0.015,
    scale_step: float = 0.005,
) -> tuple[float, float, float, float, float]:
    """
    Recherche (east_m, north_m, scale_x, scale_y, dice).

    1) Translation seule (scale=1)
    2) Echelle isotropique autour du meilleur pic
    3) Legere anisotropie (±1 pas) si utile
    """
    # 1) Translation
    dx_px, dy_px, _, dice0, _ = search_alignment_chamfer(
        plan_mask,
        feature_collection,
        bounds,
        meters_per_pixel,
        seed_radius_m=seed_radius_m,
        seed_step_m=seed_step_m,
        scale_x=1.0,
        scale_y=1.0,
    )
    best_e = dx_px * meters_per_pixel
    best_n = -dy_px * meters_per_pixel
    best_sx = best_sy = 1.0
    best_d = float(dice0)

    # 2) Echelle isotropique
    scales = np.arange(1.0 - scale_range, 1.0 + scale_range + 1e-12, scale_step)
    local_r = min(6.0, float(seed_radius_m))
    for s in scales:
        if abs(float(s) - 1.0) < 1e-9:
            continue
        dx_px, dy_px, _, dice, _ = search_alignment_chamfer(
            plan_mask,
            feature_collection,
            bounds,
            meters_per_pixel,
            seed_radius_m=local_r,
            seed_step_m=max(0.75, seed_step_m / 2.0),
            scale_x=float(s),
            scale_y=float(s),
        )
        # recentre la recherche autour du meilleur translation connu
        e = dx_px * meters_per_pixel
        n = -dy_px * meters_per_pixel
        if dice > best_d + 1e-6:
            best_d = float(dice)
            best_e, best_n = e, n
            best_sx = best_sy = float(s)

    # 3) Anisotropie legere (±1 pas) autour de l'echelle isotrope
    if abs(best_sx - 1.0) > 1e-6 or best_d > 0:
        for dsx in (-scale_step, 0.0, scale_step):
            for dsy in (-scale_step, 0.0, scale_step):
                sx = best_sx + dsx
                sy = best_sy + dsy
                if abs(sx - 1.0) < 1e-9 and abs(sy - 1.0) < 1e-9:
                    continue
                if abs(sx - 1.0) > scale_range + 1e-9 or abs(sy - 1.0) > scale_range + 1e-9:
                    continue
                dx_px, dy_px, _, dice, _ = search_alignment_chamfer(
                    plan_mask,
                    feature_collection,
                    bounds,
                    meters_per_pixel,
                    seed_radius_m=local_r,
                    seed_step_m=max(0.75, seed_step_m / 2.0),
                    scale_x=float(sx),
                    scale_y=float(sy),
                )
                e = dx_px * meters_per_pixel
                n = -dy_px * meters_per_pixel
                if dice > best_d + 1e-6:
                    best_d = float(dice)
                    best_e, best_n = e, n
                    best_sx, best_sy = float(sx), float(sy)

    return best_e, best_n, best_sx, best_sy, best_d


def correlate_orange_to_cadastre(
    plan_bgr: np.ndarray,
    bounds_wgs84: dict,
    meters_per_pixel: float,
    search_radius_m: float = 30.0,
    maplibre_coordinates: list[list[float]] | None = None,
    debug_dir: str | None = None,
) -> AlignResult:
    """
    Recalage fin Orange par correlation (matchTemplate + phaseCorrelate).

    Fenetre ±search_radius_m : extrait le masque batis/parcelles du plan,
    rasterise le cadastre IGN, trouve (dx, dy) metriques au pic TM_CCOEFF_NORMED.
    """
    notes: list[str] = []
    h, w = plan_bgr.shape[:2]
    mpp = float(meters_per_pixel)
    if mpp <= 0:
        return AlignResult(ok=False, method="cadastre_bad_mpp", notes=["mpp invalide"])

    try:
        plan_mask = extract_orange_structure_mask(plan_bgr)
        if float(np.mean(plan_mask > 0)) < 0.002:
            plan_mask = extract_cadastral_edge_mask(plan_bgr)
            notes.append("mask_fallback=cadastral_edges")
        else:
            notes.append("mask=orange_structure")

        ink_frac = float(np.mean(plan_mask > 0))
        notes.append(f"plan_edge_frac={ink_frac:.4f}")
        if ink_frac < 0.0015:
            return AlignResult(
                ok=False, method="cadastre_no_edges", notes=notes + ["masque vide"]
            )

        pad_m = float(search_radius_m) + 5.0
        fc = fetch_cadastre_parcels(bounds_wgs84, pad_frac=0.25, pad_m=pad_m)
        n_parcels = len(fc.get("features") or [])
        notes.append(f"parcels={n_parcels}")
        if n_parcels < 3:
            return AlignResult(
                ok=False,
                method="cadastre_empty",
                parcel_count=n_parcels,
                notes=notes,
            )

        # Downscale pour rapidite (garde mpp effectif)
        plan_s, scale = _downscale(plan_mask, 700)
        ph, pw = plan_s.shape[:2]
        mpp_s = mpp / max(scale, 1e-9)
        pad_px = int(math.ceil(float(search_radius_m) / mpp_s))
        pad_px = max(pad_px, 2)

        # Emprise elargie (±search) en mercator
        cx = 0.5 * (float(bounds_wgs84["west"]) + float(bounds_wgs84["east"]))
        cy = 0.5 * (float(bounds_wgs84["south"]) + float(bounds_wgs84["north"]))
        mx, my = lonlat_to_mercator(cx, cy)
        half_w = 0.5 * (
            lonlat_to_mercator(float(bounds_wgs84["east"]), cy)[0]
            - lonlat_to_mercator(float(bounds_wgs84["west"]), cy)[0]
        )
        half_h = 0.5 * (
            lonlat_to_mercator(cx, float(bounds_wgs84["north"]))[1]
            - lonlat_to_mercator(cx, float(bounds_wgs84["south"]))[1]
        )
        # Facteur pad en metres mercator (approx)
        pad_mx = pad_px * (2.0 * half_w / max(pw - 1, 1))
        pad_my = pad_px * (2.0 * half_h / max(ph - 1, 1))
        big = {
            "west": mercator_to_lonlat(mx - half_w - pad_mx, my)[0],
            "east": mercator_to_lonlat(mx + half_w + pad_mx, my)[0],
            "south": mercator_to_lonlat(mx, my - half_h - pad_my)[1],
            "north": mercator_to_lonlat(mx, my + half_h + pad_my)[1],
        }
        cad_pad = rasterize_cadastre_edges(
            fc, big, pw + 2 * pad_px, ph + 2 * pad_px, True
        )

        templ = plan_s.astype(np.float32)
        hay = cad_pad.astype(np.float32)
        if float(templ.max()) < 1 or float(hay.max()) < 1:
            return AlignResult(
                ok=False,
                method="cadastre_empty_raster",
                parcel_count=n_parcels,
                notes=notes + ["raster vide"],
            )
        templ = templ / float(templ.max())
        hay = hay / float(hay.max())

        # matchTemplate : pic a (pad,pad) = alignement nul
        res = cv2.matchTemplate(hay, templ, cv2.TM_CCOEFF_NORMED)
        _min_v, max_v, _min_l, max_l = cv2.minMaxLoc(res)
        peak_x, peak_y = int(max_l[0]), int(max_l[1])
        dx_px = float(peak_x - pad_px)  # + = plan doit aller a l'est en georef
        dy_px = float(peak_y - pad_px)  # + = sud image
        east_m = dx_px * mpp_s
        north_m = -dy_px * mpp_s
        score = float(max_v)
        notes.append(
            f"matchTemplate peak=({peak_x},{peak_y}) pad={pad_px} "
            f"score={score:.4f}"
        )

        # Raffinement sub-pixel via phaseCorrelate autour du pic
        x0 = pad_px + int(round(dx_px))
        y0 = pad_px + int(round(dy_px))
        if 0 <= x0 < cad_pad.shape[1] - pw and 0 <= y0 < cad_pad.shape[0] - ph:
            cad_crop = cad_pad[y0 : y0 + ph, x0 : x0 + pw].astype(np.float64)
            a = plan_s.astype(np.float64)
            if float(cad_crop.max()) > 0 and float(a.max()) > 0:
                a = a / float(a.max())
                b = cad_crop / float(cad_crop.max())
                win = cv2.createHanningWindow((pw, ph), cv2.CV_64F)
                shift, phase_resp = cv2.phaseCorrelate(a * win, b * win)
                notes.append(f"phase_resp={float(phase_resp):.4f}")
                if float(phase_resp) >= 0.05 and abs(shift[0]) < 12 and abs(shift[1]) < 12:
                    east_m += float(shift[0]) * mpp_s
                    north_m += -float(shift[1]) * mpp_s

        # Clamp fenetre de recherche
        lim = float(search_radius_m)
        east_m = float(np.clip(east_m, -lim, lim))
        north_m = float(np.clip(north_m, -lim, lim))
        shift_m = math.hypot(east_m, north_m)
        notes.append(f"shift_m=({east_m:.2f},{north_m:.2f})")

        if debug_dir:
            try:
                from pathlib import Path

                out = Path(debug_dir)
                out.mkdir(parents=True, exist_ok=True)
                sb = shift_bounds(bounds_wgs84, east_m, north_m)
                cad_full = rasterize_cadastre_edges(fc, sb, w, h, True)
                cv2.imencode(".png", plan_mask.astype(np.uint8))[1].tofile(
                    str(out / "debug_align_plan_edges.png")
                )
                cv2.imencode(".png", cad_full.astype(np.uint8))[1].tofile(
                    str(out / "debug_align_cadastre_edges.png")
                )
                overlay = np.zeros((h, w, 3), dtype=np.uint8)
                overlay[:, :, 1] = np.clip(cad_full, 0, 255).astype(np.uint8)
                overlay[:, :, 2] = np.clip(plan_mask, 0, 255).astype(np.uint8)
                cv2.imencode(".png", overlay)[1].tofile(
                    str(out / "debug_align_overlay.png")
                )
            except Exception as exc:
                notes.append(f"debug_write_failed:{exc}")

        # Accepte si score raisonnable et deplacement non nul ou score net
        if score < 0.05 and shift_m < 0.3:
            return AlignResult(
                ok=False,
                method="cadastre_low_confidence",
                dx_m=east_m,
                dy_m=north_m,
                response=score,
                parcel_count=n_parcels,
                notes=notes + ["correlation trop faible"],
            )
        if shift_m > lim + 0.5:
            return AlignResult(
                ok=False,
                method="cadastre_shift_too_large",
                dx_m=east_m,
                dy_m=north_m,
                response=score,
                parcel_count=n_parcels,
                notes=notes,
            )

        if maplibre_coordinates and len(maplibre_coordinates) == 4:
            ml = apply_alignment_to_maplibre(
                maplibre_coordinates, east_m, north_m, 1.0, 1.0
            )
            new_bounds = bounds_from_maplibre(ml)
        else:
            new_bounds = shift_bounds(bounds_wgs84, east_m, north_m)
            ml = maplibre_corners_from_bounds(
                new_bounds["west"],
                new_bounds["south"],
                new_bounds["east"],
                new_bounds["north"],
            )
        return AlignResult(
            ok=True,
            method="cadastre_match_template",
            dx_m=east_m,
            dy_m=north_m,
            scale_x=1.0,
            scale_y=1.0,
            response=score,
            parcel_count=n_parcels,
            bounds_wgs84=new_bounds,
            maplibre_coordinates=ml,
            corners_wgs84=corners_dict_from_maplibre(ml),
            notes=notes,
        )
    except urllib.error.HTTPError as exc:
        return AlignResult(
            ok=False,
            method="cadastre_http_error",
            notes=notes + [f"HTTP {exc.code}"],
        )
    except Exception as exc:
        return AlignResult(ok=False, method="cadastre_error", notes=notes + [str(exc)])


def apply_alignment_to_bounds(
    bounds: dict,
    dx_px: float,
    dy_px: float,
    rotation_deg: float,
    meters_per_pixel: float,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
) -> dict:
    b = scale_bounds(bounds, scale_x, scale_y)
    b = rotate_bounds_about_center(b, rotation_deg)
    return shift_bounds(b, dx_px * meters_per_pixel, -dy_px * meters_per_pixel)


def apply_alignment_to_maplibre(
    coords: list[list[float]],
    east_m: float,
    north_m: float,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
) -> list[list[float]]:
    ml = scale_maplibre_about_center(coords, scale_x, scale_y)
    return shift_maplibre_coordinates(ml, east_m, north_m)


def align_plan_to_cadastre(
    plan_bgr: np.ndarray,
    bounds_wgs84: dict,
    meters_per_pixel: float,
    max_shift_m: float = 200.0,
    seed_radius_m: float = 180.0,
    debug_dir: str | None = None,
    mode: str = "auto",
    maplibre_coordinates: list[list[float]] | None = None,
) -> AlignResult:
    """
    Aligne le plan sur le cadastre IGN.

    mode:
      - \"coarse\" : grande recherche Dice (offsets cartouche)
      - \"fine\"   : recalage fin translation + echelle + phaseCorrelate (~4-15 m)
      - \"auto\"   : fine si seed_radius_m <= 40, sinon coarse
    """
    notes: list[str] = []
    h, w = plan_bgr.shape[:2]
    if mode == "auto":
        mode = "fine" if float(seed_radius_m) <= 40.0 else "coarse"

    try:
        if mode == "fine":
            plan_mask = extract_orange_structure_mask(plan_bgr)
            notes.append("mask=orange_structure")
        else:
            plan_mask = extract_cadastral_edge_mask(plan_bgr)
            notes.append("mask=cadastral_edges")
        # Fallback si masque trop pauvre
        if float(np.mean(plan_mask > 0)) < 0.002:
            plan_mask = extract_cadastral_edge_mask(plan_bgr)
            notes.append("mask_fallback=cadastral_edges")

        ink_frac = float(np.mean(plan_mask > 0))
        notes.append(f"plan_edge_frac={ink_frac:.4f}")
        if ink_frac < 0.0015:
            return AlignResult(
                ok=False, method="cadastre_no_edges", notes=notes + ["masque vide"]
            )

        fetch_pad_m = float(seed_radius_m) + (40.0 if mode == "fine" else 80.0)
        fc = fetch_cadastre_parcels(
            bounds_wgs84, pad_frac=0.35 if mode == "fine" else 0.50, pad_m=fetch_pad_m
        )
        n_parcels = len(fc.get("features") or [])
        notes.append(f"parcels={n_parcels}")
        notes.append(f"search_radius_m={seed_radius_m}")
        notes.append(f"mode={mode}")
        if n_parcels < 3:
            return AlignResult(
                ok=False,
                method="cadastre_empty",
                parcel_count=n_parcels,
                notes=notes,
            )

        plan_s, _ = _downscale(plan_mask, 500)
        plan_bin = (plan_s > 0).astype(np.uint8)
        plan_n = max(1, int(np.count_nonzero(plan_bin)))
        cad0 = rasterize_cadastre_edges(
            fc, bounds_wgs84, plan_s.shape[1], plan_s.shape[0], True
        )
        cad0_bin = cad0 > 0
        inter0 = int(np.count_nonzero(plan_bin.astype(bool) & cad0_bin))
        cad0_n = int(np.count_nonzero(cad0_bin))
        dice_seed = (
            (2.0 * inter0) / float(plan_n + cad0_n) if (plan_n + cad0_n) > 0 else 0.0
        )

        scale_x = scale_y = 1.0
        if mode == "fine":
            east_m, north_m, scale_x, scale_y, score = search_alignment_with_scale(
                plan_mask,
                fc,
                bounds_wgs84,
                meters_per_pixel,
                seed_radius_m=float(seed_radius_m),
                seed_step_m=max(1.0, float(seed_radius_m) / 8.0),
                scale_range=0.012,
                scale_step=0.004,
            )
            east_m, north_m, phase_resp = refine_phase_correlate(
                plan_mask,
                fc,
                bounds_wgs84,
                meters_per_pixel,
                east_m,
                north_m,
                scale_x,
                scale_y,
            )
            notes.append(f"phase_resp={phase_resp:.4f}")
            # Micro-grille ±3 m autour du pic phaseCorrelate
            best_e, best_n, best_d = east_m, north_m, score
            for de in (-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0):
                for dn in (-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0):
                    se, sn = east_m + de, north_m + dn
                    sb = shift_bounds(
                        scale_bounds(bounds_wgs84, scale_x, scale_y), se, sn
                    )
                    cad = rasterize_cadastre_edges(
                        fc, sb, plan_s.shape[1], plan_s.shape[0], True
                    )
                    cad_bin = cad > 0
                    cad_n = int(np.count_nonzero(cad_bin))
                    if cad_n < 40:
                        continue
                    inter = int(np.count_nonzero(plan_bin.astype(bool) & cad_bin))
                    if inter < 25:
                        continue
                    dice = (2.0 * inter) / float(plan_n + cad_n)
                    if dice > best_d + 1e-6:
                        best_d, best_e, best_n = dice, se, sn
            east_m, north_m, score = best_e, best_n, best_d
            dx_px = east_m / meters_per_pixel
            dy_px = -north_m / meters_per_pixel
            rot = 0.0
            method = "cadastre_fine_phase"
            min_improve = 0.004
            min_score = 0.045
        else:
            dx_px, dy_px, rot, score, _ = search_alignment_chamfer(
                plan_mask,
                fc,
                bounds_wgs84,
                meters_per_pixel,
                seed_radius_m=seed_radius_m,
                seed_step_m=10.0,
            )
            east_m = dx_px * meters_per_pixel
            north_m = -dy_px * meters_per_pixel
            method = "cadastre_dice"
            min_improve = 0.012
            min_score = 0.06

        notes.append(
            f"dice_seed={dice_seed:.4f} dice_best={score:.4f} "
            f"shift_m=({east_m:.2f},{north_m:.2f}) "
            f"scale=({scale_x:.4f},{scale_y:.4f})"
        )

        if debug_dir:
            try:
                from pathlib import Path

                out = Path(debug_dir)
                out.mkdir(parents=True, exist_ok=True)
                sb = shift_bounds(
                    scale_bounds(bounds_wgs84, scale_x, scale_y), east_m, north_m
                )
                cad_full = rasterize_cadastre_edges(fc, sb, w, h, True)
                cv2.imencode(".png", plan_mask.astype(np.uint8))[1].tofile(
                    str(out / "debug_align_plan_edges.png")
                )
                cv2.imencode(".png", cad_full.astype(np.uint8))[1].tofile(
                    str(out / "debug_align_cadastre_edges.png")
                )
                overlay = np.zeros((h, w, 3), dtype=np.uint8)
                overlay[:, :, 1] = np.clip(cad_full, 0, 255).astype(np.uint8)
                overlay[:, :, 2] = np.clip(plan_mask, 0, 255).astype(np.uint8)
                cv2.imencode(".png", overlay)[1].tofile(
                    str(out / "debug_align_overlay.png")
                )
            except Exception as exc:
                notes.append(f"debug_write_failed:{exc}")

        improved = score >= dice_seed + min_improve and score >= min_score
        # En mode fine, accepte aussi un micro-shift coherent meme si Dice deja bon
        if mode == "fine" and score >= max(dice_seed, min_score) and (
            abs(east_m) > 0.4 or abs(north_m) > 0.4 or abs(scale_x - 1) > 0.002
        ):
            improved = score >= dice_seed - 0.002
        shift_m = math.hypot(east_m, north_m)
        if not improved:
            return AlignResult(
                ok=False,
                method="cadastre_low_confidence",
                dx_m=east_m,
                dy_m=north_m,
                scale_x=scale_x,
                scale_y=scale_y,
                rotation_deg=rot,
                response=score,
                parcel_count=n_parcels,
                notes=notes + ["pas d'amelioration dice significative"],
            )
        if shift_m > max_shift_m:
            return AlignResult(
                ok=False,
                method="cadastre_shift_too_large",
                dx_m=east_m,
                dy_m=north_m,
                scale_x=scale_x,
                scale_y=scale_y,
                rotation_deg=rot,
                response=score,
                parcel_count=n_parcels,
                notes=notes + [f"shift={shift_m:.1f}m"],
            )

        if maplibre_coordinates and len(maplibre_coordinates) == 4:
            ml = apply_alignment_to_maplibre(
                maplibre_coordinates, east_m, north_m, scale_x, scale_y
            )
            new_bounds = bounds_from_maplibre(ml)
        else:
            new_bounds = apply_alignment_to_bounds(
                bounds_wgs84,
                dx_px,
                dy_px,
                rot,
                meters_per_pixel,
                scale_x=scale_x,
                scale_y=scale_y,
            )
            ml = maplibre_corners_from_bounds(
                new_bounds["west"],
                new_bounds["south"],
                new_bounds["east"],
                new_bounds["north"],
            )
        return AlignResult(
            ok=True,
            method=method,
            dx_m=east_m,
            dy_m=north_m,
            scale_x=scale_x,
            scale_y=scale_y,
            rotation_deg=rot,
            response=score,
            parcel_count=n_parcels,
            bounds_wgs84=new_bounds,
            maplibre_coordinates=ml,
            corners_wgs84=corners_dict_from_maplibre(ml),
            notes=notes,
        )
    except urllib.error.HTTPError as exc:
        return AlignResult(
            ok=False,
            method="cadastre_http_error",
            notes=notes + [f"HTTP {exc.code}"],
        )
    except Exception as exc:
        return AlignResult(ok=False, method="cadastre_error", notes=notes + [str(exc)])


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Test alignement cadastre")
    parser.add_argument("image", type=Path)
    parser.add_argument("meta_json", type=Path)
    parser.add_argument("-o", "--debug-dir", type=Path, default=None)
    args = parser.parse_args()
    data = np.fromfile(str(args.image), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    meta = json.loads(args.meta_json.read_text(encoding="utf-8"))
    res = align_plan_to_cadastre(
        img,
        meta["bounds_wgs84"],
        float(meta.get("meters_per_pixel") or 0.085),
        debug_dir=str(args.debug_dir) if args.debug_dir else None,
    )
    print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
