#!/usr/bin/env python3
"""
Recalage visuel d'un calque DICT raster sur le cadastre IGN.

Pipeline :
  1. BBox V1 (WGS84 ou Lambert 93) → image de reference IGN (WMS, sinon API vecteur)
  2. Isolation des traits structurants (parcelles / batis) sur le plan et la reference
  3. Matching SIFT (fallback ORB) + RANSAC → (dx, dy, dtheta)
  4. Si score > 70 % : BBox affinee ; sinon conservation de la V1

Usage :
  from cadastre_matcher import recalibrer_layer
  bbox2, score = recalibrer_layer(image_bgr, {"west":..., "south":..., "east":..., "north":...})
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Reutilise les helpers geo / masques deja eprouves
from align_cadastre import (
    extract_cadastral_edge_mask,
    extract_orange_structure_mask,
    fetch_cadastre_parcels,
    lonlat_to_mercator,
    mercator_to_lonlat,
    rasterize_cadastre_edges,
    rotate_bounds_about_center,
    shift_bounds,
)

USER_AGENT = "dict-merger/cadastre-matcher"
WMS_ENDPOINTS = (
    "https://data.geopf.fr/wms-r/wms",
    "https://data.geopf.fr/wms-v/ows",
)
WMS_LAYER = "CADASTRALPARCELS.PARCELLAIRE_EXPRESS"
CONFIDENCE_ACCEPT = 0.70
MAX_SHIFT_M = 80.0
MAX_ROT_DEG = 8.0


# ---------------------------------------------------------------------------
# BBox helpers
# ---------------------------------------------------------------------------

def _normalize_bbox(bbox: dict[str, Any]) -> dict[str, float]:
    """Accepte WGS84 {west,south,east,north} ou coins L93 / aliases."""
    if not isinstance(bbox, dict):
        raise TypeError("bbox_initiale doit etre un dict")

    # Lambert 93 explicite
    if bbox.get("crs") in ("EPSG:2154", "L93", "Lambert93") or "xmin" in bbox:
        xmin = float(bbox.get("xmin", bbox.get("west", 0)))
        ymin = float(bbox.get("ymin", bbox.get("south", 0)))
        xmax = float(bbox.get("xmax", bbox.get("east", 0)))
        ymax = float(bbox.get("ymax", bbox.get("north", 0)))
        try:
            from pyproj import Transformer

            to_wgs = Transformer.from_crs("EPSG:2154", "EPSG:4326", always_xy=True)
            w, s = to_wgs.transform(xmin, ymin)
            e, n = to_wgs.transform(xmax, ymax)
            return {
                "west": float(min(w, e)),
                "south": float(min(s, n)),
                "east": float(max(w, e)),
                "north": float(max(s, n)),
            }
        except Exception as exc:
            raise RuntimeError(f"Conversion L93→WGS84 impossible : {exc}") from exc

    keys = ("west", "south", "east", "north")
    if all(k in bbox for k in keys):
        w, s, e, n = (float(bbox[k]) for k in keys)
        # Swap uniquement si clairement inverse (west≈latitude FR, south≈longitude)
        looks_lat_first = (41.0 <= w <= 51.5) and (-5.5 <= s <= 10.0)
        looks_lon_first = (-5.5 <= w <= 10.0) and (41.0 <= s <= 51.5)
        if looks_lat_first and not looks_lon_first:
            w, s, e, n = s, w, n, e
        return {
            "west": float(min(w, e)),
            "south": float(min(s, n)),
            "east": float(max(w, e)),
            "north": float(max(s, n)),
        }
    raise ValueError(
        "bbox_initiale invalide — attendu {west,south,east,north} ou L93 xmin/ymin/xmax/ymax"
    )


def _bbox_meters_per_pixel(bbox: dict[str, float], width_px: int, height_px: int) -> float:
    cx = 0.5 * (bbox["west"] + bbox["east"])
    cy = 0.5 * (bbox["south"] + bbox["north"])
    mx0, _ = lonlat_to_mercator(bbox["west"], cy)
    mx1, _ = lonlat_to_mercator(bbox["east"], cy)
    _, my0 = lonlat_to_mercator(cx, bbox["south"])
    _, my1 = lonlat_to_mercator(cx, bbox["north"])
    width_m = abs(mx1 - mx0)
    height_m = abs(my1 - my0)
    mpp_x = width_m / max(1, width_px)
    mpp_y = height_m / max(1, height_px)
    return float(0.5 * (mpp_x + mpp_y))


def _pad_bbox_mercator(bbox: dict[str, float], pad_m: float) -> dict[str, float]:
    cx = 0.5 * (bbox["west"] + bbox["east"])
    cy = 0.5 * (bbox["south"] + bbox["north"])
    mx, my = lonlat_to_mercator(cx, cy)
    half_w = 0.5 * (
        lonlat_to_mercator(bbox["east"], cy)[0] - lonlat_to_mercator(bbox["west"], cy)[0]
    )
    half_h = 0.5 * (
        lonlat_to_mercator(cx, bbox["north"])[1] - lonlat_to_mercator(cx, bbox["south"])[1]
    )
    half_w += float(pad_m)
    half_h += float(pad_m)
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


# ---------------------------------------------------------------------------
# Reference IGN (WMS puis vecteur)
# ---------------------------------------------------------------------------

def fetch_cadastre_wms(
    bbox: dict[str, float],
    width: int,
    height: int,
    timeout_s: float = 40.0,
) -> np.ndarray | None:
    """
    Telecharge une image PNG du parcellaire IGN a la resolution demandee.
    BBOX en EPSG:3857 (WMS 1.3.0 : xmin,ymin,xmax,ymax).
    """
    # Limite Geoplateforme : rester raisonnable
    width = int(max(64, min(width, 2048)))
    height = int(max(64, min(height, 2048)))
    mx0, my0 = lonlat_to_mercator(bbox["west"], bbox["south"])
    mx1, my1 = lonlat_to_mercator(bbox["east"], bbox["north"])
    xmin, xmax = min(mx0, mx1), max(mx0, mx1)
    ymin, ymax = min(my0, my1), max(my0, my1)

    style_variants = ("", "normal", "PCI vecteur")
    headers = {"User-Agent": USER_AGENT, "Accept": "image/png,*/*"}

    for base in WMS_ENDPOINTS:
        for style in style_variants:
            params = {
                "SERVICE": "WMS",
                "VERSION": "1.3.0",
                "REQUEST": "GetMap",
                "LAYERS": WMS_LAYER,
                "STYLES": style,
                "FORMAT": "image/png",
                "CRS": "EPSG:3857",
                "BBOX": f"{xmin},{ymin},{xmax},{ymax}",
                "WIDTH": str(width),
                "HEIGHT": str(height),
                "TRANSPARENT": "TRUE",
            }
            qs = urllib.parse.urlencode(params)
            url = f"{base}?{qs}"
            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    raw = resp.read()
                if not raw or len(raw) < 200:
                    continue
                if raw[:200].lstrip().startswith(b"<"):
                    continue
                arr = np.frombuffer(raw, dtype=np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is None or img.size == 0:
                    continue
                if img.shape[0] != height or img.shape[1] != width:
                    img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
                return img
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError):
                continue
    return None


def fetch_cadastre_reference(
    bbox: dict[str, float],
    width: int,
    height: int,
    pad_m: float = 0.0,
) -> tuple[np.ndarray, dict[str, float], str]:
    """
    Retourne (image_bgr, bbox_utilisee, method) a la resolution demandee.
    Preferer WMS ; fallback rasterisation API Etalab.
    """
    width = int(max(64, min(width, 2048)))
    height = int(max(64, min(height, 2048)))
    bb = _pad_bbox_mercator(bbox, pad_m) if pad_m > 0 else dict(bbox)

    mpp = _bbox_meters_per_pixel(bbox, width, height)
    if pad_m > 0 and mpp > 0:
        extra = int(math.ceil(2.0 * pad_m / mpp))
        ref_w = min(2048, width + extra)
        ref_h = min(2048, height + extra)
    else:
        ref_w, ref_h = width, height

    wms = fetch_cadastre_wms(bb, ref_w, ref_h)
    if wms is not None:
        return wms, bb, "wms"

    fc = fetch_cadastre_parcels(bb, pad_frac=0.05, pad_m=max(5.0, pad_m * 0.25))
    edges = rasterize_cadastre_edges(fc, bb, ref_w, ref_h, filled=True)
    canvas = np.full((ref_h, ref_w, 3), 250, dtype=np.uint8)
    edge_u8 = np.clip(edges, 0, 255).astype(np.uint8)
    # Epaissir pour SIFT / correlation
    edge_u8 = cv2.dilate(
        edge_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1
    )
    canvas[edge_u8 > 0] = (30, 30, 30)
    return canvas, bb, "apicarto_vector"


# ---------------------------------------------------------------------------
# Masques structurants
# ---------------------------------------------------------------------------

def isolate_structure_mask(image_bgr: np.ndarray, mode: str = "auto") -> np.ndarray:
    """
    Masque binaire uint8 des traits cadastraux / batis.
    mode: auto | orange | generic | reference
    """
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("image vide")

    if image_bgr.ndim == 2:
        bgr = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
    elif image_bgr.shape[2] == 4:
        # Preferer RGB opaque ; alpha = fond
        alpha = image_bgr[:, :, 3]
        bgr = cv2.cvtColor(image_bgr[:, :, :3], cv2.COLOR_BGRA2BGR)
        bgr[alpha < 8] = (255, 255, 255)
    else:
        bgr = image_bgr

    mode_l = (mode or "auto").lower()
    if mode_l == "orange":
        mask = extract_orange_structure_mask(bgr)
    elif mode_l == "reference":
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        # Uniquement traits fins (pas les aplats gris du WMS)
        edges = cv2.Canny(gray, 50, 150)
        dark = ((gray < 90) & (gray > 2)).astype(np.uint8) * 255
        mask = cv2.bitwise_or(edges, dark)
        mask = cv2.dilate(
            mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)), iterations=1
        ).astype(np.float32)
    else:
        mask = extract_cadastral_edge_mask(bgr)
        if float(np.mean(mask > 0)) < 0.002:
            mask = extract_orange_structure_mask(bgr)

    u8 = np.clip(mask, 0, 255).astype(np.uint8)
    # Affinage leger
    u8 = cv2.morphologyEx(
        u8,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)),
    )
    return u8


# ---------------------------------------------------------------------------
# Feature matching (SIFT / ORB + RANSAC)
# ---------------------------------------------------------------------------

def _make_detector() -> tuple[Any, str]:
    try:
        sift = cv2.SIFT_create(nfeatures=5000, contrastThreshold=0.03, edgeThreshold=12)
        return sift, "SIFT"
    except Exception:
        orb = cv2.ORB_create(nfeatures=5000, scaleFactor=1.2, nlevels=8)
        return orb, "ORB"


def _match_features(
    desc1: np.ndarray,
    desc2: np.ndarray,
    detector_name: str,
) -> list[cv2.DMatch]:
    if desc1 is None or desc2 is None or len(desc1) < 4 or len(desc2) < 4:
        return []
    if detector_name == "SIFT":
        matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
        knn = matcher.knnMatch(desc1, desc2, k=2)
        good: list[cv2.DMatch] = []
        for pair in knn:
            if len(pair) < 2:
                continue
            m, n = pair
            if m.distance < 0.75 * n.distance:
                good.append(m)
        return good
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = matcher.match(desc1, desc2)
    matches = sorted(matches, key=lambda m: m.distance)
    return matches[: max(40, len(matches) // 2)]


def estimate_transform_feature_match(
    plan_mask: np.ndarray,
    ref_mask: np.ndarray,
) -> dict[str, Any]:
    """
    Estime translation + rotation (et homographie) entre plan et reference.
    Convention pixels : dx>0 = plan decale a droite vs ref → correction Est negative
    (le contenu du plan doit glisser vers la gauche pour coller au cadastre).
    """
    det, name = _make_detector()
    kp1, des1 = det.detectAndCompute(plan_mask, None)
    kp2, des2 = det.detectAndCompute(ref_mask, None)
    matches = _match_features(des1, des2, name)

    out: dict[str, Any] = {
        "ok": False,
        "method": f"feature_{name.lower()}",
        "detector": name,
        "n_kp_plan": len(kp1 or []),
        "n_kp_ref": len(kp2 or []),
        "n_matches": len(matches),
        "n_inliers": 0,
        "dx_px": 0.0,
        "dy_px": 0.0,
        "dtheta_deg": 0.0,
        "confidence": 0.0,
    }
    if len(matches) < 8 or not kp1 or not kp2:
        return out

    src = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    # Affine partiel (translation + rotation + echelle uniforme) plus stable que H pleine
    M, inliers = cv2.estimateAffinePartial2D(
        src,
        dst,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0,
        maxIters=4000,
        confidence=0.995,
    )
    if M is None:
        H, inl_h = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
        if H is None:
            return out
        # Approx translation depuis H
        dx = float(H[0, 2])
        dy = float(H[1, 2])
        dtheta = math.degrees(math.atan2(float(H[1, 0]), float(H[0, 0])))
        n_inl = int(inl_h.sum()) if inl_h is not None else 0
        out.update(
            {
                "ok": n_inl >= 8,
                "method": f"homography_{name.lower()}",
                "n_inliers": n_inl,
                "dx_px": dx,
                "dy_px": dy,
                "dtheta_deg": dtheta,
                "H": H,
            }
        )
    else:
        a, b = float(M[0, 0]), float(M[0, 1])
        dx, dy = float(M[0, 2]), float(M[1, 2])
        dtheta = math.degrees(math.atan2(b, a))
        n_inl = int(inliers.sum()) if inliers is not None else 0
        out.update(
            {
                "ok": n_inl >= 6,
                "method": f"affine_{name.lower()}",
                "n_inliers": n_inl,
                "dx_px": dx,
                "dy_px": dy,
                "dtheta_deg": dtheta,
                "M": M,
            }
        )

    # Score : inliers / matches + densite absolue
    ratio = out["n_inliers"] / max(1, out["n_matches"])
    density = min(1.0, out["n_inliers"] / 35.0)
    volume = min(1.0, out["n_inliers"] / 80.0)
    conf = 0.40 * ratio + 0.35 * density + 0.25 * volume
    # Penalite rotation / translation absurde (appliquee plus bas aussi)
    if abs(out["dtheta_deg"]) > MAX_ROT_DEG:
        conf *= 0.4
    out["confidence"] = float(max(0.0, min(1.0, conf)))
    return out


def estimate_transform_template(
    plan_mask: np.ndarray,
    ref_mask: np.ndarray,
    search_pad_px: int,
) -> dict[str, Any]:
    """Fallback correlation (matchTemplate) si le feature matching est faible."""
    out: dict[str, Any] = {
        "ok": False,
        "method": "match_template",
        "dx_px": 0.0,
        "dy_px": 0.0,
        "dtheta_deg": 0.0,
        "confidence": 0.0,
        "n_inliers": 0,
        "n_matches": 0,
    }
    ph, pw = plan_mask.shape[:2]
    rh, rw = ref_mask.shape[:2]
    if rw < pw or rh < ph:
        return out

    # Centrer le plan dans la reference elargie
    templ = plan_mask
    hay = ref_mask
    if float(np.mean(templ > 0)) < 0.001 or float(np.mean(hay > 0)) < 0.001:
        return out

    res = cv2.matchTemplate(hay, templ, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    # Position attendue si alignement nul : pad en haut-gauche
    expect_x = max(0, (rw - pw) // 2)
    expect_y = max(0, (rh - ph) // 2)
    if search_pad_px > 0:
        expect_x = search_pad_px
        expect_y = search_pad_px
    peak_x, peak_y = int(max_loc[0]), int(max_loc[1])
    dx = float(peak_x - expect_x)
    dy = float(peak_y - expect_y)

    # Raffinement phaseCorrelate
    try:
        a = templ.astype(np.float64)
        y0 = max(0, min(peak_y, rh - ph))
        x0 = max(0, min(peak_x, rw - pw))
        b = hay[y0 : y0 + ph, x0 : x0 + pw].astype(np.float64)
        if b.shape == a.shape:
            win = cv2.createHanningWindow((pw, ph), cv2.CV_64F)
            shift, resp = cv2.phaseCorrelate(a * win, b * win)
            dx += float(shift[0])
            dy += float(shift[1])
            max_val = max(float(max_val), float(resp))
    except Exception:
        pass

    conf = float(max(0.0, min(1.0, (float(max_val) - 0.15) / 0.70)))
    out.update(
        {
            "ok": float(max_val) >= 0.25,
            "dx_px": dx,
            "dy_px": dy,
            "confidence": conf,
            "peak": float(max_val),
            "n_inliers": int(40 * conf),
            "n_matches": 40,
        }
    )
    return out


# ---------------------------------------------------------------------------
# API publique
# ---------------------------------------------------------------------------

def recalibrer_layer(
    image_crop: np.ndarray,
    bbox_initiale: dict[str, Any],
    *,
    confidence_threshold: float = CONFIDENCE_ACCEPT,
    search_radius_m: float = 40.0,
    mask_mode: str = "auto",
    debug_dir: str | Path | None = None,
) -> tuple[dict[str, float], float]:
    """
    Recale un raster DICT sur le cadastre IGN.

    Parameters
    ----------
    image_crop : image BGR / BGRA / gray du plan rogne
    bbox_initiale : emprise V1 {west,south,east,north} WGS84 (ou L93)

    Returns
    -------
    (bbox_corrigee, score_confiance)
        score dans [0, 1]. Si score <= threshold, bbox_corrigee == bbox V1.
    """
    bbox0 = _normalize_bbox(bbox_initiale)
    if image_crop is None or image_crop.size == 0:
        return dict(bbox0), 0.0

    h0, w0 = image_crop.shape[:2]
    mpp0 = _bbox_meters_per_pixel(bbox0, w0, h0)
    if mpp0 <= 0 or not math.isfinite(mpp0):
        return dict(bbox0), 0.0

    # Travailler a resolution reduite (WMS + SIFT plus fiables)
    max_side = 900
    scale = 1.0
    if max(h0, w0) > max_side:
        scale = max_side / float(max(h0, w0))
    work_w = max(64, int(round(w0 * scale)))
    work_h = max(64, int(round(h0 * scale)))
    mpp = mpp0 / scale  # metres par pixel au niveau de travail

    if image_crop.shape[0] != work_h or image_crop.shape[1] != work_w:
        img_work = cv2.resize(image_crop, (work_w, work_h), interpolation=cv2.INTER_AREA)
    else:
        img_work = image_crop

    pad_m = float(search_radius_m)
    pad_px = int(math.ceil(pad_m / mpp))

    try:
        ref_img, ref_bbox, ref_method = fetch_cadastre_reference(
            bbox0, work_w, work_h, pad_m=pad_m
        )
    except Exception:
        return dict(bbox0), 0.0

    plan_mask = isolate_structure_mask(img_work, mode=mask_mode)
    ref_mask = isolate_structure_mask(ref_img, mode="reference")

    # Si le masque plan est trop vide, essayer l'autre mode
    if float(np.mean(plan_mask > 0)) < 0.002:
        alt = "generic" if mask_mode == "orange" else "orange"
        plan_mask = isolate_structure_mask(img_work, mode=alt)

    feat = estimate_transform_feature_match(plan_mask, ref_mask)
    templ = estimate_transform_template(plan_mask, ref_mask, search_pad_px=pad_px)

    # Repli : correlateur cadastre deja eprouve (vecteur API + matchTemplate)
    corr: dict[str, Any] = {
        "ok": False,
        "method": "align_cadastre_corr",
        "dx_px": 0.0,
        "dy_px": 0.0,
        "dtheta_deg": 0.0,
        "confidence": 0.0,
        "n_inliers": 0,
    }
    try:
        from align_cadastre import correlate_orange_to_cadastre

        img_for_corr = image_crop
        if img_for_corr.ndim == 2:
            img_for_corr = cv2.cvtColor(img_for_corr, cv2.COLOR_GRAY2BGR)
        elif img_for_corr.shape[2] == 4:
            img_for_corr = cv2.cvtColor(img_for_corr[:, :, :3], cv2.COLOR_BGRA2BGR)

        align = correlate_orange_to_cadastre(
            img_for_corr,
            bbox0,
            mpp0,
            search_radius_m=pad_m,
            debug_dir=str(debug_dir) if debug_dir else None,
        )
        if align is not None:
            # Convertir shift metrique → pixels travail (meme convention)
            # dx_m Est positif = contenu a corriger vers l'est
            resp = float(getattr(align, "response", 0.0) or 0.0)
            # Remap TM_CCOEFF_NORMED → confiance (0.30 ≈ 70 %)
            conf_c = float(max(0.0, min(1.0, (resp - 0.05) / 0.36)))
            if not align.ok:
                conf_c = min(conf_c, 0.55)
            corr.update(
                {
                    "ok": bool(align.ok),
                    "method": f"align_cadastre:{align.method}",
                    "dx_px": float(align.dx_m) / mpp,
                    "dy_px": -float(align.dy_m) / mpp,
                    "dtheta_deg": float(align.rotation_deg or 0.0),
                    "confidence": conf_c,
                    "n_inliers": int(40 * conf_c),
                    "east_m_direct": float(align.dx_m),
                    "north_m_direct": float(align.dy_m),
                    "raw_response": resp,
                }
            )
    except Exception as exc:
        corr["method"] = f"align_cadastre_error:{exc}"

    candidates = [feat, templ, corr]
    best = max(candidates, key=lambda d: float(d.get("confidence") or 0.0))

    dtheta = float(best.get("dtheta_deg") or 0.0)

    # Preferer les metres directs du correlateur align_cadastre si choisi
    if "east_m_direct" in best:
        east_m = float(best["east_m_direct"])
        north_m = float(best["north_m_direct"])
        dx_px = east_m / mpp
        dy_px = -north_m / mpp
    else:
        dx_raw = float(best.get("dx_px") or 0.0)
        dy_raw = float(best.get("dy_px") or 0.0)
        method = str(best.get("method") or "")
        if method.startswith(("affine", "homography", "feature")):
            dx_px = dx_raw - float(pad_px)
            dy_px = dy_raw - float(pad_px)
        else:
            dx_px = dx_raw
            dy_px = dy_raw
        east_m = dx_px * mpp
        north_m = -dy_px * mpp

    score = float(best.get("confidence") or 0.0)
    shift_norm = math.hypot(east_m, north_m)
    if shift_norm > MAX_SHIFT_M:
        score *= max(0.0, 1.0 - (shift_norm - MAX_SHIFT_M) / MAX_SHIFT_M)
    if abs(dtheta) > MAX_ROT_DEG:
        score *= 0.35

    notes = {
        "ref_method": ref_method,
        "match_method": best.get("method"),
        "east_m": east_m,
        "north_m": north_m,
        "dtheta_deg": dtheta,
        "dx_px": dx_px,
        "dy_px": dy_px,
        "mpp_work": mpp,
        "mpp_native": mpp0,
        "work_size": [work_w, work_h],
        "feat_conf": feat.get("confidence"),
        "templ_conf": templ.get("confidence"),
        "corr_conf": corr.get("confidence"),
        "n_inliers": best.get("n_inliers"),
        "plan_edge_frac": float(np.mean(plan_mask > 0)),
        "ref_edge_frac": float(np.mean(ref_mask > 0)),
        "ref_bbox": ref_bbox,
    }

    if debug_dir is not None:
        out = Path(debug_dir)
        out.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / "debug_plan_mask.png"), plan_mask)
        cv2.imwrite(str(out / "debug_ref_mask.png"), ref_mask)
        cv2.imwrite(str(out / "debug_ref_img.png"), ref_img)
        (out / "debug_match.json").write_text(
            json.dumps(
                {**notes, "score": score},
                ensure_ascii=False,
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )

    if score < float(confidence_threshold) or shift_norm > MAX_SHIFT_M * 1.25:
        return dict(bbox0), float(max(0.0, min(1.0, score)))

    bbox1 = shift_bounds(bbox0, east_m, north_m)
    if abs(dtheta) > 0.15 and abs(dtheta) <= MAX_ROT_DEG:
        bbox1 = rotate_bounds_about_center(bbox1, dtheta)

    return bbox1, float(max(0.0, min(1.0, score)))


# ---------------------------------------------------------------------------
# CLI / test autonome
# ---------------------------------------------------------------------------

def _load_image_unicode(path: Path) -> np.ndarray | None:
    raw = np.fromfile(str(path), dtype=np.uint8)
    if raw.size == 0:
        return None
    return cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)


# (operator_id, label, filename tokens) — Enedis en tete pour le tri
_OPERATOR_HINTS: list[tuple[str, str, tuple[str, ...]]] = [
    ("enedis", "Enedis", ("ENEDIS",)),
    ("orange", "Orange", ("ORANGE",)),
    ("sdeeg", "SDEEG", ("SDEEG",)),
    ("eau_bordeaux", "Regie Eau Bordeaux", ("REGIE-EAU", "EAU-BORDEAUX", "REGIE_EAU")),
    ("grdf", "GRDF", ("GRDF",)),
]


def _detect_operator_from_filename(name: str) -> tuple[str, str] | None:
    upper = name.upper()
    for op_id, label, tokens in _OPERATOR_HINTS:
        if any(tok in upper for tok in tokens):
            return op_id, label
    return None


def _list_data_pdfs(root: Path, prefer_enedis: bool = True) -> list[Path]:
    data = root / "data"
    if not data.is_dir():
        return []
    pdfs = sorted(p for p in data.glob("*.pdf") if p.is_file())
    if not prefer_enedis:
        return pdfs

    def sort_key(p: Path) -> tuple[int, str]:
        op = _detect_operator_from_filename(p.name)
        # Enedis = 0, autres avec calque = 1, GRDF = 2, inconnu = 3
        if op is None:
            return (3, p.name.lower())
        order = {"enedis": 0, "orange": 1, "sdeeg": 1, "eau_bordeaux": 1, "grdf": 2}
        return (order.get(op[0], 3), p.name.lower())

    return sorted(pdfs, key=sort_key)


def _bbox_center_shift_m(
    bbox_from: dict[str, float], bbox_to: dict[str, float]
) -> tuple[float, float]:
    c0x = 0.5 * (bbox_from["west"] + bbox_from["east"])
    c0y = 0.5 * (bbox_from["south"] + bbox_from["north"])
    c1x = 0.5 * (bbox_to["west"] + bbox_to["east"])
    c1y = 0.5 * (bbox_to["south"] + bbox_to["north"])
    mx0, my0 = lonlat_to_mercator(c0x, c0y)
    mx1, my1 = lonlat_to_mercator(c1x, c1y)
    return float(mx1 - mx0), float(my1 - my0)


def _bbox_from_plan_meta(
    meta: dict[str, Any],
    width_px: int,
    height_px: int,
) -> dict[str, float]:
    """Extrais une BBox WGS84 depuis bounds / maplibre / PR GCP."""
    if meta.get("bounds_wgs84"):
        return _normalize_bbox(meta["bounds_wgs84"])

    ml = meta.get("maplibre_coordinates")
    if isinstance(ml, list) and len(ml) >= 2:
        lons = [float(c[0]) for c in ml]
        lats = [float(c[1]) for c in ml]
        return _normalize_bbox(
            {
                "west": min(lons),
                "south": min(lats),
                "east": max(lons),
                "north": max(lats),
            }
        )

    corners = meta.get("corners_wgs84") or (meta.get("georef") or {}).get(
        "corners_wgs84"
    )
    if isinstance(corners, dict) and corners:
        lons, lats = [], []
        for v in corners.values():
            if isinstance(v, dict) and "longitude" in v:
                lons.append(float(v["longitude"]))
                lats.append(float(v["latitude"]))
        if lons:
            return _normalize_bbox(
                {
                    "west": min(lons),
                    "south": min(lats),
                    "east": max(lons),
                    "north": max(lats),
                }
            )

    # Fallback Eau / plans PR : affine pixel → lon/lat sur les GCP
    prs = meta.get("points_reference") or {}
    pix = meta.get("pr_pixels") or {}
    keys = [k for k in prs if k in pix]
    if len(keys) >= 2:
        src = np.float32([[float(pix[k]["x"]), float(pix[k]["y"])] for k in keys])
        dst = np.float32(
            [
                [float(prs[k]["longitude"]), float(prs[k]["latitude"])]
                for k in keys
            ]
        )
        if len(keys) >= 3:
            M, _ = cv2.estimateAffinePartial2D(src.reshape(-1, 1, 2), dst.reshape(-1, 1, 2))
        else:
            M = None
        if M is None:
            # Translation+echelle approx depuis 2 points
            dx_px = float(src[1, 0] - src[0, 0])
            dy_px = float(src[1, 1] - src[0, 1])
            dlon = float(dst[1, 0] - dst[0, 0])
            dlat = float(dst[1, 1] - dst[0, 1])
            # Utiliser l'emprise des PR elargie
            pad_frac = 0.15
            lons = [float(dst[i, 0]) for i in range(len(dst))]
            lats = [float(dst[i, 1]) for i in range(len(dst))]
            w0, e0 = min(lons), max(lons)
            s0, n0 = min(lats), max(lats)
            dw, dh = (e0 - w0) * pad_frac, (n0 - s0) * pad_frac
            return _normalize_bbox(
                {"west": w0 - dw, "south": s0 - dh, "east": e0 + dw, "north": n0 + dh}
            )
        corners_px = np.float32(
            [[0, 0], [width_px, 0], [width_px, height_px], [0, height_px]]
        )
        ones = np.ones((4, 1), dtype=np.float32)
        pts = np.hstack([corners_px, ones]) @ M.T
        lons = [float(p[0]) for p in pts]
        lats = [float(p[1]) for p in pts]
        return _normalize_bbox(
            {
                "west": min(lons),
                "south": min(lats),
                "east": max(lons),
                "north": max(lats),
            }
        )

    raise RuntimeError("Impossible de deriver bounds_wgs84 depuis les metadonnees")


def _load_plan_assets(
    png: Path, js: Path, *, undo_cadastre_align: bool = True
) -> tuple[np.ndarray, dict[str, float]]:
    img = _load_image_unicode(png)
    if img is None:
        raise RuntimeError(f"Image illisible : {png}")
    meta = json.loads(js.read_text(encoding="utf-8"))
    h, w = img.shape[:2]
    bbox = _bbox_from_plan_meta(meta, w, h)
    if undo_cadastre_align:
        align = meta.get("align_cadastre") or {}
        if align.get("ok"):
            bbox = shift_bounds(
                bbox,
                -float(align.get("dx_m") or 0.0),
                -float(align.get("dy_m") or 0.0),
            )
    return img, bbox


def _prepare_operator_assets(
    op_id: str,
    pdf: Path,
    out_dir: Path,
) -> tuple[np.ndarray, dict[str, float], str]:
    """
    Extrait (ou recharge) le plan + BBox V1 pour un concessionnaire.
    Retourne (image, bbox, mask_mode).
    """
    op_dir = out_dir / op_id
    op_dir.mkdir(parents=True, exist_ok=True)

    if op_id == "orange":
        png, js = op_dir / "orange_plan.png", op_dir / "orange_plan.json"
        if not (png.is_file() and js.is_file()):
            from parse_orange import process_pdf

            print(f"  Extraction Orange → {op_dir} …", flush=True)
            process_pdf(pdf, op_dir, dpi=300, page_num=2)
        img, bbox = _load_plan_assets(png, js, undo_cadastre_align=True)
        return img, bbox, "orange"

    if op_id == "sdeeg":
        png, js = op_dir / "sdeeg_plan.png", op_dir / "sdeeg_plan.json"
        if not (png.is_file() and js.is_file()):
            from parse_sdeeg import process_pdf

            print(f"  Extraction SDEEG → {op_dir} …", flush=True)
            process_pdf(pdf, op_dir, dpi=300)
        img, bbox = _load_plan_assets(png, js, undo_cadastre_align=False)
        return img, bbox, "auto"

    if op_id == "eau_bordeaux":
        png, js = op_dir / "eau_plan.png", op_dir / "eau_plan.json"
        if not (png.is_file() and js.is_file()):
            from parse_eau_bordeaux import process_pdf

            print(f"  Extraction Eau → {op_dir} …", flush=True)
            process_pdf(pdf, op_dir, dpi=300)
        img, bbox = _load_plan_assets(png, js, undo_cadastre_align=False)
        return img, bbox, "auto"

    if op_id == "enedis":
        png = op_dir / "plan_de_synthese_assemble.png"
        js = op_dir / "plan_de_synthese_assemble.json"
        if not (png.is_file() and js.is_file()):
            from assemble_dict_plans import main as assemble_enedis_main
            from parse_enedis import process_pdf

            print(f"  Extraction Enedis → {op_dir} …", flush=True)
            process_pdf(pdf, op_dir, dpi=300)
            print(f"  Assemblage Enedis → {op_dir} …", flush=True)
            rc = assemble_enedis_main(["-i", str(op_dir), "-o", str(op_dir)])
            if rc != 0 or not png.is_file():
                raise RuntimeError(
                    "Assemblage Enedis echoue (dalles / PR manquants ?)"
                )
        img, bbox = _load_plan_assets(png, js, undo_cadastre_align=False)
        return img, bbox, "auto"

    if op_id == "grdf":
        raise RuntimeError("GRDF : pas de calque raster a recaler")

    raise RuntimeError(f"Concessionnaire non supporte pour le matching : {op_id}")


def _run_match_case(
    *,
    label: str,
    img: np.ndarray,
    bbox_v1: dict[str, float],
    shift_east: float,
    shift_north: float,
    threshold: float,
    mask_mode: str,
    debug_dir: Path,
) -> dict[str, Any]:
    biased = shift_bounds(bbox_v1, shift_east, shift_north)
    bbox2, score = recalibrer_layer(
        img,
        biased,
        confidence_threshold=threshold,
        search_radius_m=45.0,
        mask_mode=mask_mode,
        debug_dir=debug_dir,
    )
    de, dn = _bbox_center_shift_m(biased, bbox2)
    accepted = score >= threshold
    return {
        "label": label,
        "score": float(score),
        "east_m": de,
        "north_m": dn,
        "accepted": accepted,
        "image_size": (int(img.shape[1]), int(img.shape[0])),
        "bbox_v1": bbox_v1,
    }


def main(argv: list[str] | None = None) -> int:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Test recalage cadastre IGN (SIFT/ORB + WMS) sur data/."
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        default=None,
        help="PDF unique (sinon : tous les PDF de data/, Enedis en priorite)",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Image crop deja extraite (PNG) — mode manuel",
    )
    parser.add_argument(
        "--bbox",
        type=Path,
        default=None,
        help="JSON contenant bounds_wgs84 (avec --image)",
    )
    parser.add_argument("--shift-east", type=float, default=12.0)
    parser.add_argument("--shift-north", type=float, default=8.0)
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=root / ".workdir" / "test_cadastre_match",
    )
    parser.add_argument("--threshold", type=float, default=CONFIDENCE_ACCEPT)
    parser.add_argument(
        "--skip-selftest",
        action="store_true",
        help="Ne pas executer le self-test WMS",
    )
    parser.add_argument(
        "--enedis-only",
        action="store_true",
        help="Ne tester que le PDF Enedis dans data/",
    )
    args = parser.parse_args(argv)

    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    print("--- cadastre_matcher : test autonome ---", flush=True)

    # --- Self-test WMS -------------------------------------------------
    if not args.skip_selftest:
        print("\n[self-test] WMS IGN vs BBox biaisee", flush=True)
        demo_bbox = {
            "west": -0.5037,
            "south": 44.8229,
            "east": -0.4999,
            "north": 44.8248,
        }
        try:
            demo_img, _, demo_method = fetch_cadastre_reference(
                demo_bbox, 800, 520, pad_m=0.0
            )
            print(
                f"  Reference : {demo_method} "
                f"{demo_img.shape[1]}×{demo_img.shape[0]}",
                flush=True,
            )
            row = _run_match_case(
                label="WMS self-test",
                img=demo_img,
                bbox_v1=demo_bbox,
                shift_east=float(args.shift_east),
                shift_north=float(args.shift_north),
                threshold=float(args.threshold),
                mask_mode="reference",
                debug_dir=out_dir / "selftest",
            )
            results.append(row)
            print(
                f"  → {row['label']}: score={row['score'] * 100:.1f}%  "
                f"Est={row['east_m']:+.2f} m  Nord={row['north_m']:+.2f} m  "
                f"({'OK' if row['accepted'] else 'rejet'})",
                flush=True,
            )
        except Exception as exc:
            print(f"  [warn] self-test WMS : {exc}", flush=True)

    # --- Mode manuel image+bbox ----------------------------------------
    if args.image and args.bbox:
        print("\n[manuel] Image / BBox fournies", flush=True)
        img = _load_image_unicode(args.image.resolve())
        if img is None:
            print("Image illisible", file=sys.stderr)
            return 1
        raw = json.loads(args.bbox.read_text(encoding="utf-8"))
        bbox_v1 = _normalize_bbox(raw.get("bounds_wgs84") or raw)
        row = _run_match_case(
            label="Manuel",
            img=img,
            bbox_v1=bbox_v1,
            shift_east=float(args.shift_east),
            shift_north=float(args.shift_north),
            threshold=float(args.threshold),
            mask_mode="auto",
            debug_dir=out_dir / "manuel",
        )
        results.append(row)
    else:
        # --- Boucle PDF data/ (ou --pdf) --------------------------------
        if args.pdf is not None:
            pdfs = [args.pdf.resolve()]
            if not pdfs[0].is_file():
                print(f"PDF introuvable : {pdfs[0]}", file=sys.stderr)
                return 1
        else:
            pdfs = _list_data_pdfs(root, prefer_enedis=True)
            if args.enedis_only:
                pdfs = [
                    p
                    for p in pdfs
                    if (d := _detect_operator_from_filename(p.name))
                    and d[0] == "enedis"
                ]
            if not pdfs:
                print(
                    "Aucun PDF dans data/. Placez les DICT ou passez --pdf.",
                    file=sys.stderr,
                )
                return 1

        print(f"\n[data/] {len(pdfs)} PDF a tester", flush=True)
        for pdf in pdfs:
            detected = _detect_operator_from_filename(pdf.name)
            if detected is None:
                print(f"\n• {pdf.name}\n  [skip] concessionnaire non reconnu", flush=True)
                results.append(
                    {
                        "label": pdf.stem[:40],
                        "score": 0.0,
                        "east_m": 0.0,
                        "north_m": 0.0,
                        "accepted": False,
                        "skip": "inconnu",
                    }
                )
                continue

            op_id, label = detected
            print(f"\n• {label} — {pdf.name}", flush=True)

            if op_id == "grdf":
                print("  [skip] pas de calque raster (infos / no_network)", flush=True)
                results.append(
                    {
                        "label": label,
                        "score": 0.0,
                        "east_m": 0.0,
                        "north_m": 0.0,
                        "accepted": False,
                        "skip": "no_raster",
                    }
                )
                continue

            try:
                img, bbox_v1, mask_mode = _prepare_operator_assets(
                    op_id, pdf, out_dir
                )
            except Exception as exc:
                print(f"  [erreur] preparation : {exc}", flush=True)
                results.append(
                    {
                        "label": label,
                        "score": 0.0,
                        "east_m": 0.0,
                        "north_m": 0.0,
                        "accepted": False,
                        "skip": f"prep:{exc}",
                    }
                )
                continue

            print(
                f"  Image {img.shape[1]}×{img.shape[0]}  "
                f"BBox W={bbox_v1['west']:.6f} S={bbox_v1['south']:.6f} "
                f"E={bbox_v1['east']:.6f} N={bbox_v1['north']:.6f}",
                flush=True,
            )
            print(
                f"  Biais injecte : Est={args.shift_east:+.2f} m  "
                f"Nord={args.shift_north:+.2f} m",
                flush=True,
            )

            row = _run_match_case(
                label=label,
                img=img,
                bbox_v1=bbox_v1,
                shift_east=float(args.shift_east),
                shift_north=float(args.shift_north),
                threshold=float(args.threshold),
                mask_mode=mask_mode,
                debug_dir=out_dir / op_id,
            )
            results.append(row)
            print(
                f"  → score={row['score'] * 100:.1f}%  "
                f"Est={row['east_m']:+.2f} m  Nord={row['north_m']:+.2f} m  "
                f"({'ACCEPTE' if row['accepted'] else 'REJETE'})",
                flush=True,
            )

    # --- Recapitulatif -------------------------------------------------
    print("\n=== Recapitulatif (score & decalages) ===", flush=True)
    print(
        f"{'Concessionnaire':<28} {'Score':>8} {'Est(m)':>10} {'Nord(m)':>10}  Statut",
        flush=True,
    )
    print("-" * 72, flush=True)
    for row in results:
        if row.get("skip"):
            statut = f"skip ({row['skip']})"
            print(
                f"{row['label']:<28} {'—':>8} {'—':>10} {'—':>10}  {statut}",
                flush=True,
            )
            continue
        statut = "ACCEPTE" if row["accepted"] else "REJETE"
        print(
            f"{row['label']:<28} {row['score'] * 100:7.1f}% "
            f"{row['east_m']:+10.2f} {row['north_m']:+10.2f}  {statut}",
            flush=True,
        )
    print("-" * 72, flush=True)
    print(f"Debug : {out_dir}", flush=True)
    print("--- Termine ---", flush=True)

    summary_path = out_dir / "match_summary.json"
    summary_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
