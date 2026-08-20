#!/usr/bin/env python3
"""
Nettoyage automatique des legendes / cartouches sur les calques DICT.

Detecte les blocs parasites (tableaux de legende, QR, logos, bandeaux)
via fermeture morphologique + contours, puis les masque en Alpha=0
tout en preservant les traces filaires (reseaux / voiries).

Usage :
  from clean_overlays import clean_overlay
  cleaned, info = clean_overlay(img, operator="orange", debug_dir=export_dir)
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

# Marge de securite autour des zones masquees (px)
SAFE_DILATE_PX = 5


@dataclass
class CleanInfo:
    operator: str
    boxes: list[dict] = field(default_factory=list)
    banners: list[str] = field(default_factory=list)
    pixels_masked: int = 0
    wire_pixels_preserved: int = 0
    debug_mask: str | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def imwrite_unicode(path: str | Path, image: np.ndarray) -> bool:
    path = Path(path)
    ext = path.suffix if path.suffix else ".png"
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        return False
    buf.tofile(str(path))
    return True


def _ensure_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def _ensure_bgra(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    if img.shape[2] == 3:
        out = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        out[:, :, 3] = 255
        return out
    return img.copy()


def force_light_background_transparent(
    img: np.ndarray,
    lum_thr: int = 240,
    sat_thr: int = 35,
) -> np.ndarray:
    """
    Fond blanc / gris clair → Alpha = 0 (Enedis / Eau / SDEEG).
    Conserve les pixels encre / couleur.
    """
    out = _ensure_bgra(img)
    bgr = out[:, :, :3]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    light = (gray.astype(np.int16) >= int(lum_thr)) & (sat < int(sat_thr))
    out[light, 3] = 0
    out[light, 0] = 0
    out[light, 1] = 0
    out[light, 2] = 0
    return out


def _ink_mask(bgr: np.ndarray, lum_thr: int = 245) -> np.ndarray:
    """Pixels non-fond (encre / couleur)."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    # Fond clair peu sature ; encre = reste
    bg = (gray >= lum_thr) & (sat < 28)
    return np.where(bg, np.uint8(0), np.uint8(255))


def _wire_protect_mask(bgr: np.ndarray, ink: np.ndarray) -> np.ndarray:
    """
    Masque des traces filaires (lignes fines continues) a ne pas effacer.
    Combine extraction morphologique horizontale/verticale/diagonale legere
    et composantes allongees.
    """
    # Lignes fines : ouverture directionnelle
    k_h = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 1))
    k_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 17))
    k_d1 = np.eye(11, dtype=np.uint8) * 255
    k_d2 = np.fliplr(k_d1)

    lines = np.zeros_like(ink)
    for k in (k_h, k_v, k_d1, k_d2):
        opened = cv2.morphologyEx(ink, cv2.MORPH_OPEN, k)
        lines = cv2.bitwise_or(lines, opened)

    # Couleur saturee (reseaux colores) meme si courte
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    colorful = ((hsv[:, :, 1] >= 50) & (hsv[:, :, 2] <= 230)).astype(np.uint8) * 255
    # Amincit : retire gros aplats (legendes colorees)
    colorful = cv2.morphologyEx(
        colorful,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )
    # Ne garde que les structures fines (faible densite locale)
    dens = cv2.blur(colorful.astype(np.float32) / 255.0, (15, 15))
    thin_color = ((colorful > 0) & (dens < 0.35)).astype(np.uint8) * 255

    wires = cv2.bitwise_or(lines, thin_color)

    # Composantes allongees dans l'encre
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        (ink > 0).astype(np.uint8), connectivity=8
    )
    elong = np.zeros_like(ink)
    h, w = ink.shape
    min_area = max(40, int(0.00002 * h * w))
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = max(1, int(stats[i, cv2.CC_STAT_WIDTH]))
        bh = max(1, int(stats[i, cv2.CC_STAT_HEIGHT]))
        if area < min_area:
            continue
        aspect = max(bw, bh) / float(min(bw, bh))
        fill = area / float(bw * bh)
        # Ligne : tres allongee, faible remplissage
        if aspect >= 4.0 and fill < 0.35:
            elong[labels == i] = 255
        elif aspect >= 2.5 and fill < 0.22 and area > min_area * 3:
            elong[labels == i] = 255

    wires = cv2.bitwise_or(wires, elong)
    # Legere dilatation pour couvrir l'epaisseur du trait
    wires = cv2.dilate(
        wires, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1
    )
    return wires


def _is_rectangular(contour: np.ndarray, bbox_area: float) -> float:
    """Score 0..1 de rectangularite (approx polygone + extent)."""
    peri = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, 0.04 * peri, True)
    area = float(cv2.contourArea(contour))
    if bbox_area <= 1:
        return 0.0
    extent = area / bbox_area
    hull = cv2.convexHull(contour)
    hull_a = float(cv2.contourArea(hull)) or 1.0
    solidity = area / hull_a
    n = len(approx)
    rect_bonus = 1.0 if 4 <= n <= 8 else (0.7 if n <= 10 else 0.4)
    return float(np.clip(0.45 * extent + 0.35 * solidity + 0.20 * rect_bonus, 0, 1))


def _corner_margin_bonus(x: int, y: int, bw: int, bh: int, w: int, h: int) -> float:
    """Privilegie les blocs en bord / coin (legendes typiques)."""
    cx = x + bw / 2.0
    cy = y + bh / 2.0
    # Distance normalisee au bord le plus proche
    edge = min(cx, cy, w - cx, h - cy) / max(1.0, 0.5 * min(w, h))
    if edge < 0.12:
        return 0.25
    if edge < 0.22:
        return 0.12
    return 0.0


def detect_dense_boxes(
    bgr: np.ndarray,
    ink: np.ndarray,
    close_k: int = 21,
    min_area_frac: float = 0.004,
    max_area_frac: float = 0.28,
) -> list[tuple[int, int, int, int, float]]:
    """
    Detecte les rectangles denses (legendes, QR, logos, tableaux).
    Retourne [(x, y, w, h, score), ...].
    """
    h, w = ink.shape
    img_area = float(h * w)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (close_k, close_k))
    closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, k, iterations=1)
    # Deuxieme passe plus douce pour fusionner lignes de texte
    k2 = cv2.getStructuringElement(cv2.MORPH_RECT, (max(9, close_k // 2), max(9, close_k // 2)))
    closed = cv2.morphologyEx(closed, cv2.MORPH_CLOSE, k2, iterations=1)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[tuple[int, int, int, int, float]] = []

    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = bw * bh
        frac = area / img_area
        if frac < min_area_frac or frac > max_area_frac:
            continue
        aspect = max(bw, bh) / float(min(bw, bh))
        if aspect > 8.0:
            # Bandeau tres long : gere a part
            continue
        rect_score = _is_rectangular(cnt, float(area))
        if rect_score < 0.42:
            continue
        roi = ink[y : y + bh, x : x + bw]
        dens = float(np.mean(roi > 0)) if roi.size else 0.0
        # Legende / QR : densite d'encre elevee dans le blob ferme
        closed_roi = closed[y : y + bh, x : x + bw]
        fill = float(np.mean(closed_roi > 0)) if closed_roi.size else 0.0
        if dens < 0.08 and fill < 0.35:
            continue
        # QR / logo : souvent carre et tres dense
        square_bonus = 0.15 if 0.7 <= (bw / float(bh)) <= 1.4 and dens > 0.25 else 0.0
        score = (
            0.35 * rect_score
            + 0.30 * min(1.0, dens * 2.0)
            + 0.20 * fill
            + square_bonus
            + _corner_margin_bonus(x, y, bw, bh, w, h)
        )
        if score < 0.48:
            continue
        boxes.append((x, y, bw, bh, float(score)))

    # NMS leger : fusionne boites tres chevauchantes (garde la plus scoree)
    boxes.sort(key=lambda t: -t[4])
    kept: list[tuple[int, int, int, int, float]] = []
    for b in boxes:
        x, y, bw, bh, sc = b
        overlap = False
        for kx, ky, kw, kh, _ in kept:
            ix0, iy0 = max(x, kx), max(y, ky)
            ix1, iy1 = min(x + bw, kx + kw), min(y + bh, ky + kh)
            iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
            inter = iw * ih
            union = bw * bh + kw * kh - inter
            if union > 0 and inter / union > 0.55:
                overlap = True
                break
        if not overlap:
            kept.append(b)
    return kept


def detect_qr_pads(bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
    """
    Detecte les QR codes (OpenCV) et renvoie des boites pixel (x,y,w,h)
    legerement dilatees.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    det = cv2.QRCodeDetector()
    boxes: list[tuple[int, int, int, int]] = []
    h, w = gray.shape

    def _pts_to_box(pts: np.ndarray) -> tuple[int, int, int, int] | None:
        if pts is None or len(pts) == 0:
            return None
        p = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
        x0 = int(np.floor(p[:, 0].min()))
        y0 = int(np.floor(p[:, 1].min()))
        x1 = int(np.ceil(p[:, 0].max()))
        y1 = int(np.ceil(p[:, 1].max()))
        pad = max(6, int(0.08 * max(x1 - x0, y1 - y0)))
        x0 = max(0, x0 - pad)
        y0 = max(0, y0 - pad)
        x1 = min(w, x1 + pad)
        y1 = min(h, y1 + pad)
        if x1 - x0 < 20 or y1 - y0 < 20:
            return None
        return x0, y0, x1 - x0, y1 - y0

    try:
        ok, pts = det.detect(gray)
        if ok and pts is not None:
            b = _pts_to_box(pts)
            if b:
                boxes.append(b)
    except Exception:
        pass

    try:
        if hasattr(det, "detectAndDecodeMulti"):
            ok_m, _infos, points, _ = det.detectAndDecodeMulti(gray)
            if ok_m and points is not None:
                for pts in points:
                    b = _pts_to_box(pts)
                    if b and b not in boxes:
                        boxes.append(b)
    except Exception:
        pass

    return boxes


def expand_qr_to_legend_pad(
    bgr: np.ndarray,
    qr_box: tuple[int, int, int, int],
    max_left: int = 420,
    max_down: int = 900,
) -> tuple[int, int, int, int]:
    """
    Etend une boite QR vers le pave legende Orange (logo + texte + QR + tableau).
    S'arrete apres la zone dense sous le QR (regle noire ou chute de densite).
    """
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    qx, qy, qw, qh = qr_box
    qx0, qy0, qx1, qy1 = qx, qy, qx + qw, qy + qh

    search_x0 = max(0, qx0 - max_left)
    search_x1 = min(w, qx1 + 80)
    y_end = min(h, qy1 + max_down)
    band = gray[qy1:y_end, search_x0:search_x1]
    if band.size:
        row_dark = (band < 45).mean(axis=1)
        row_ink = (band < 210).mean(axis=1)
        # 1) premiere regle noire sous le QR
        rule_y = None
        for i, d in enumerate(row_dark):
            if d > 0.30 and float(np.mean(row_dark[i : i + 3])) > 0.22:
                rule_y = qy1 + i + 5
                break
        # 2) continue sous la regle tant que densite texte/couleurs haute
        if rule_y is not None:
            y_end = rule_y
            # Tableau legende colore souvent sous la regle — etendre tant
            # que la densite d'encre reste significative
            for y in range(rule_y, min(h, rule_y + 550)):
                local = gray[y : min(h, y + 8), search_x0:search_x1]
                if local.size == 0:
                    break
                dens = float(np.mean(local < 210))
                if dens < 0.04 and y > rule_y + 80:
                    y_end = y
                    break
                y_end = y + 1
        else:
            # Pas de regle : s'arrete quand densite chute
            y_end = min(h, qy1 + int(2.2 * qh))
            for i, d in enumerate(row_ink):
                if i > int(1.5 * qh) and d < 0.05:
                    y_end = qy1 + i
                    break

    x0 = search_x0
    y0 = max(0, qy0 - max(20, int(0.35 * qh)))
    x1 = search_x1
    y1 = min(h, y_end)

    roi = gray[y0:y1, x0:x1]
    if roi.size:
        cols = (roi < 210).mean(axis=0)
        for j, c in enumerate(cols):
            if c > 0.015:
                x0 = max(0, x0 + j - 12)
                break

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    orange = (
        (hsv[:, :, 0] >= 5)
        & (hsv[:, :, 0] <= 22)
        & (hsv[:, :, 1] >= 100)
        & (hsv[:, :, 2] >= 100)
    )
    zone = orange[y0:y1, max(0, qx0 - max_left) : qx0]
    if np.any(zone):
        ys, xs = np.where(zone)
        x0 = min(x0, max(0, (qx0 - max_left) + int(xs.min()) - 8))
        y0 = min(y0, max(0, y0 + int(ys.min()) - 8))

    bw = max(10, x1 - x0)
    bh = max(10, y1 - y0)
    return int(x0), int(y0), int(bw), int(bh)


def detect_orange_legend_pads(
    bgr: np.ndarray,
) -> list[tuple[int, int, int, int, float]]:
    """
    Cible les paves Orange : QR + texte compact + logo orange/noir.
    Retourne [(x,y,w,h,score), ...] — a masquer integralement (Alpha=0).
    """
    h, w = bgr.shape[:2]
    pads: list[tuple[int, int, int, int, float]] = []

    for qb in detect_qr_pads(bgr):
        x, y, bw, bh = expand_qr_to_legend_pad(bgr, qb)
        # Garde-fou : ne pas masquer plus de ~18 % de l'image
        if (bw * bh) / float(h * w) > 0.18:
            x, y, bw, bh = qb
        pads.append((x, y, bw, bh, 1.25))

    # Fallback sans QR : pavé dense + teinte orange (logo) en haut/gauche
    if not pads:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        orange = (
            (hsv[:, :, 0] >= 5)
            & (hsv[:, :, 0] <= 22)
            & (hsv[:, :, 1] >= 120)
            & (hsv[:, :, 2] >= 120)
        ).astype(np.uint8) * 255
        # Ignore les longues traces reseau : petits aplats type logo
        n, _lab, stats, _ = cv2.connectedComponentsWithStats(orange, 8)
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            x = int(stats[i, cv2.CC_STAT_LEFT])
            y = int(stats[i, cv2.CC_STAT_TOP])
            if area < 400 or area > 25000:
                continue
            if max(bw, bh) / max(1, min(bw, bh)) > 4.5:
                continue
            # Zone typique : tiers haut / gauche
            if y > 0.45 * h or x > 0.55 * w:
                continue
            # Pave autour du logo
            px0 = max(0, x - 20)
            py0 = max(0, y - 20)
            px1 = min(w, x + max(bw, 140) + 360)
            py1 = min(h, y + max(bh, 40) + 280)
            pads.append((px0, py0, px1 - px0, py1 - py0, 0.95))

    return pads


def detect_margin_banners(
    ink: np.ndarray,
    top_frac: float = 0.07,
    bottom_frac: float = 0.10,
    side_frac: float = 0.0,
    dens_thr: float = 0.12,
) -> list[tuple[int, int, int, int, str]]:
    """
    Detecte les bandeaux haut/bas (echelle, date, titres) hors cadre utile.
    """
    h, w = ink.shape
    banners: list[tuple[int, int, int, int, str]] = []
    if top_frac <= 0.001 and bottom_frac <= 0.001 and side_frac <= 0.001:
        return banners
    row_dens = (ink > 0).mean(axis=1)

    top_h = max(8, int(h * top_frac)) if top_frac > 0.001 else 0
    if top_h and float(np.mean(row_dens[:top_h])) >= dens_thr:
        # Affinage : s'arrete ou la densite chute
        y1 = top_h
        for y in range(top_h, min(h, int(h * 0.18))):
            if row_dens[y] < dens_thr * 0.55:
                y1 = y
                break
            y1 = y + 1
        banners.append((0, 0, w, y1, "top"))

    bot_h = max(8, int(h * bottom_frac)) if bottom_frac > 0.001 else 0
    if bot_h and float(np.mean(row_dens[h - bot_h :])) >= dens_thr:
        y0 = h - bot_h
        for y in range(h - bot_h, max(0, h - int(h * 0.22)), -1):
            if row_dens[y] < dens_thr * 0.55:
                y0 = y + 1
                break
            y0 = y
        banners.append((0, y0, w, h - y0, "bottom"))

    if side_frac > 0.02:
        col_dens = (ink > 0).mean(axis=0)
        left_w = max(8, int(w * side_frac))
        if float(np.mean(col_dens[:left_w])) >= dens_thr * 1.1:
            x1 = left_w
            for x in range(left_w, min(w, int(w * 0.28))):
                if col_dens[x] < dens_thr * 0.5:
                    x1 = x
                    break
                x1 = x + 1
            banners.append((0, 0, x1, h, "left"))
        right_w = max(8, int(w * side_frac))
        if float(np.mean(col_dens[w - right_w :])) >= dens_thr * 1.1:
            x0 = w - right_w
            for x in range(w - right_w, max(0, w - int(w * 0.28)), -1):
                if col_dens[x] < dens_thr * 0.5:
                    x0 = x + 1
                    break
                x0 = x
            banners.append((x0, 0, w - x0, h, "right"))

    return banners


# Presets par exploitant (fractions bandeaux / kernels)
OPERATOR_PRESETS: dict[str, dict] = {
    "orange": {
        # Pas de bandeaux : le plan cadastral dense les declenche a tort.
        # Legende / QR cibles via detect_orange_legend_pads.
        "close_k": 15,
        "top_frac": 0.0,
        "bottom_frac": 0.0,
        "side_frac": 0.0,
        "min_area_frac": 0.006,
        "max_area_frac": 0.12,
        "strict_legend": True,
    },
    "sdeeg": {
        # Fond transparent prioritaire ; bandeaux legers uniquement
        "close_k": 17,
        "top_frac": 0.03,
        "bottom_frac": 0.06,
        "side_frac": 0.0,
        "min_area_frac": 0.004,
        "max_area_frac": 0.12,
        "force_light_transparent": True,
        "lum_thr": 240,
    },
    "enedis": {
        "close_k": 23,
        "top_frac": 0.06,
        "bottom_frac": 0.08,
        "side_frac": 0.14,  # legende gauche typique A3
        "min_area_frac": 0.006,
        "max_area_frac": 0.30,
    },
    "eau": {
        "close_k": 25,
        "top_frac": 0.05,
        "bottom_frac": 0.08,
        "side_frac": 0.12,
        "min_area_frac": 0.005,
        "max_area_frac": 0.32,
    },
    "eau_bordeaux": {
        "close_k": 25,
        "top_frac": 0.05,
        "bottom_frac": 0.08,
        "side_frac": 0.12,
        "min_area_frac": 0.005,
        "max_area_frac": 0.32,
    },
    "default": {
        "close_k": 21,
        "top_frac": 0.06,
        "bottom_frac": 0.10,
        "side_frac": 0.0,
        "min_area_frac": 0.004,
        "max_area_frac": 0.25,
    },
}


def build_legend_mask(
    bgr: np.ndarray,
    operator: str = "default",
    protect_wires: bool = True,
    dilate_px: int = SAFE_DILATE_PX,
) -> tuple[np.ndarray, CleanInfo]:
    """
    Construit un masque uint8 (255 = zone a supprimer).
    """
    op = operator.lower().strip()
    preset = OPERATOR_PRESETS.get(op, OPERATOR_PRESETS["default"])
    ink = _ink_mask(bgr)
    h, w = ink.shape
    strict = bool(preset.get("strict_legend", False))

    boxes = detect_dense_boxes(
        bgr,
        ink,
        close_k=int(preset["close_k"]),
        min_area_frac=float(preset["min_area_frac"]),
        max_area_frac=float(preset["max_area_frac"]),
    )
    banners = detect_margin_banners(
        ink,
        top_frac=float(preset["top_frac"]),
        bottom_frac=float(preset["bottom_frac"]),
        side_frac=float(preset["side_frac"]),
    )

    # Masque "strict" (QR / legende Orange) : Alpha=0 total, sans protection fil
    strict_mask = np.zeros((h, w), dtype=np.uint8)
    soft_mask = np.zeros((h, w), dtype=np.uint8)
    info = CleanInfo(operator=op)

    if op == "orange" or strict:
        for x, y, bw, bh, sc in detect_orange_legend_pads(bgr):
            cv2.rectangle(
                strict_mask, (x, y), (x + bw - 1, y + bh - 1), 255, thickness=-1
            )
            info.boxes.append(
                {
                    "x": x,
                    "y": y,
                    "w": bw,
                    "h": bh,
                    "score": round(sc, 3),
                    "type": "orange_legend",
                }
            )

    for x, y, bw, bh, sc in boxes:
        # Evite de re-masquer une zone deja couverte par la legende stricte
        roi = strict_mask[y : y + bh, x : x + bw]
        if roi.size and float(np.mean(roi > 0)) > 0.55:
            continue
        cv2.rectangle(soft_mask, (x, y), (x + bw - 1, y + bh - 1), 255, thickness=-1)
        info.boxes.append(
            {"x": x, "y": y, "w": bw, "h": bh, "score": round(sc, 3), "type": "box"}
        )

    for x, y, bw, bh, kind in banners:
        cv2.rectangle(soft_mask, (x, y), (x + bw - 1, y + bh - 1), 255, thickness=-1)
        info.banners.append(kind)
        info.boxes.append(
            {"x": x, "y": y, "w": bw, "h": bh, "score": 1.0, "type": f"banner_{kind}"}
        )

    if dilate_px > 0:
        k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (dilate_px * 2 + 1, dilate_px * 2 + 1)
        )
        if np.any(strict_mask):
            strict_mask = cv2.dilate(strict_mask, k, iterations=1)
        if np.any(soft_mask):
            soft_mask = cv2.dilate(soft_mask, k, iterations=1)

    preserved = 0
    if protect_wires and np.any(soft_mask):
        wires = _wire_protect_mask(bgr, ink)
        overlap = (soft_mask > 0) & (wires > 0)
        preserved = int(np.count_nonzero(overlap))
        soft_mask = np.where(overlap, np.uint8(0), soft_mask)

    mask = cv2.bitwise_or(strict_mask, soft_mask)
    info.pixels_masked = int(np.count_nonzero(mask))
    info.wire_pixels_preserved = preserved
    return mask, info


def apply_legend_mask(
    img: np.ndarray,
    mask: np.ndarray,
    fill_rgb_white: bool = True,
) -> np.ndarray:
    """
    Applique le masque : Alpha=0 sur zones legende.
    Optionnellement peint le RGB en blanc (utile pour fonds opaques Enedis/Eau
    avant extraction reseau aval).
    """
    out = _ensure_bgra(img)
    m = mask > 0
    out[m, 3] = 0
    if fill_rgb_white:
        out[m, 0] = 255
        out[m, 1] = 255
        out[m, 2] = 255
    else:
        out[m, 0] = 0
        out[m, 1] = 0
        out[m, 2] = 0
    return out


def render_debug_mask(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Apercu : image attenuee + zones retirees en rouge."""
    base = _ensure_bgr(bgr).copy()
    overlay = base.astype(np.float32)
    overlay *= 0.45
    red = np.zeros_like(base)
    red[:, :, 2] = 255
    m = mask > 0
    for c in range(3):
        ch = overlay[:, :, c]
        ch[m] = 0.35 * ch[m] + 0.65 * red[:, :, c][m]
        overlay[:, :, c] = ch
    # Contours des zones
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.clip(overlay, 0, 255).astype(np.uint8)
    cv2.drawContours(out, contours, -1, (0, 255, 255), 2)
    return out


def clean_overlay(
    img: np.ndarray,
    operator: str = "default",
    debug_dir: str | Path | None = None,
    protect_wires: bool = True,
    dilate_px: int = SAFE_DILATE_PX,
    fill_rgb_white: bool = True,
    max_mask_frac: float = 0.72,
) -> tuple[np.ndarray, CleanInfo]:
    """
    Point d'entree : nettoie legendes/cartouches d'un calque.

    Retourne (image BGRA nettoyee, CleanInfo).
    Si aucune zone utile, masque trop agressif, ou erreur → image d'origine intacte.
    """
    try:
        bgr = _ensure_bgr(img)
        h, w = bgr.shape[:2]
        img_area = float(h * w)

        # Alpha / encre d'origine (pour mesurer ce qui resterait)
        if img.ndim == 3 and img.shape[2] == 4:
            ink0 = int(np.count_nonzero(img[:, :, 3]))
        else:
            ink0 = int(np.count_nonzero(_ink_mask(bgr)))

        mask, info = build_legend_mask(
            bgr,
            operator=operator,
            protect_wires=protect_wires,
            dilate_px=dilate_px,
        )

        # Rien a masquer → renvoyer l'original (BGRA normalise)
        if info.pixels_masked == 0 or not np.any(mask):
            out = _ensure_bgra(img)
            preset = OPERATOR_PRESETS.get(operator.lower().strip(), {})
            if preset.get("force_light_transparent"):
                out = force_light_background_transparent(
                    out,
                    lum_thr=int(preset.get("lum_thr", 240)),
                )
            if debug_dir is not None:
                debug_dir = Path(debug_dir)
                debug_dir.mkdir(parents=True, exist_ok=True)
                op = info.operator.replace(" ", "_")
                dbg_path = debug_dir / f"debug_mask_{op}.png"
                dbg = render_debug_mask(bgr, mask)
                if imwrite_unicode(dbg_path, dbg):
                    info.debug_mask = dbg_path.name
            info.notes.append("aucune zone masquee")
            print("  [clean] aucune zone masquee — image conservee", flush=True)
            return out, info

        mask_frac = info.pixels_masked / max(1.0, img_area)
        if mask_frac > max_mask_frac:
            print(
                f"  [clean] masque trop large ({mask_frac:.0%}) — image conservee",
                flush=True,
            )
            info.pixels_masked = 0
            info.boxes = []
            info.banners = []
            info.notes.append(f"mask_too_large:{mask_frac:.2f}")
            out = _ensure_bgra(img)
            preset = OPERATOR_PRESETS.get(operator.lower().strip(), {})
            if preset.get("force_light_transparent"):
                out = force_light_background_transparent(
                    out,
                    lum_thr=int(preset.get("lum_thr", 240)),
                )
            return out, info

        cleaned = apply_legend_mask(img, mask, fill_rgb_white=fill_rgb_white)

        # Preserve l'alpha existant hors masque (calques deja detoures)
        if img.ndim == 3 and img.shape[2] == 4:
            prev_a = img[:, :, 3]
            cleaned[:, :, 3] = np.where(mask > 0, np.uint8(0), prev_a)

        # SDEEG / presets : fond clair → Alpha 0 (pas de pave opaque)
        preset = OPERATOR_PRESETS.get(operator.lower().strip(), {})
        if preset.get("force_light_transparent"):
            cleaned = force_light_background_transparent(
                cleaned,
                lum_thr=int(preset.get("lum_thr", 240)),
            )

        ink1 = int(np.count_nonzero(cleaned[:, :, 3]))
        # Si le nettoyage vide presque tout le calque alpha → rollback
        if ink0 > 500 and ink1 < max(50, int(0.02 * ink0)):
            print(
                f"  [clean] rollback (encre {ink0} -> {ink1}) — image conservee",
                flush=True,
            )
            info.pixels_masked = 0
            info.boxes = []
            info.banners = []
            info.notes.append(f"rollback_empty:{ink0}->{ink1}")
            return _ensure_bgra(img), info

        if debug_dir is not None:
            debug_dir = Path(debug_dir)
            debug_dir.mkdir(parents=True, exist_ok=True)
            op = info.operator.replace(" ", "_")
            dbg_path = debug_dir / f"debug_mask_{op}.png"
            dbg = render_debug_mask(bgr, mask)
            if imwrite_unicode(dbg_path, dbg):
                info.debug_mask = dbg_path.name
                print(
                    f"  [clean] debug mask -> {dbg_path.name} "
                    f"({info.pixels_masked} px, {len(info.boxes)} zones)",
                    flush=True,
                )

        return cleaned, info
    except Exception as exc:
        print(f"  [clean] erreur ({exc}) — image conservee", flush=True)
        return _ensure_bgra(img), CleanInfo(
            operator=operator.lower().strip(),
            notes=[f"error:{exc}"],
        )


def clean_overlay_inplace_path(
    png_path: str | Path,
    operator: str,
    debug_dir: str | Path | None = None,
) -> CleanInfo:
    """Charge un PNG, nettoie, reecrit."""
    png_path = Path(png_path)
    data = np.fromfile(str(png_path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"Lecture impossible : {png_path}")
    cleaned, info = clean_overlay(
        img, operator=operator, debug_dir=debug_dir or png_path.parent
    )
    if not imwrite_unicode(png_path, cleaned):
        raise RuntimeError(f"Ecriture impossible : {png_path}")
    return info


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Nettoie legendes/cartouches d'un calque PNG (Alpha=0)."
    )
    parser.add_argument("image", type=Path, help="PNG source")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="PNG sortie (defaut: ecrase la source)",
    )
    parser.add_argument(
        "--operator",
        type=str,
        default="default",
        help="Preset : orange|sdeeg|enedis|eau|default",
    )
    parser.add_argument(
        "--debug-dir",
        type=Path,
        default=None,
        help="Dossier pour debug_mask_<operator>.png",
    )
    args = parser.parse_args(argv)

    if not args.image.is_file():
        print(f"Fichier introuvable : {args.image}", file=sys.stderr)
        return 1

    data = np.fromfile(str(args.image), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        print("Lecture OpenCV echouee", file=sys.stderr)
        return 1

    out_path = args.output or args.image
    debug_dir = args.debug_dir or out_path.parent
    cleaned, info = clean_overlay(
        img, operator=args.operator, debug_dir=debug_dir
    )
    if not imwrite_unicode(out_path, cleaned):
        print(f"Ecriture echouee : {out_path}", file=sys.stderr)
        return 1
    print(json.dumps(info.to_dict(), ensure_ascii=False, indent=2))
    print(f"OK -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
