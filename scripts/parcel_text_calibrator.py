#!/usr/bin/env python3
"""
Recalage PDF DICT via labels de numeros de parcelles.

Associe les positions (x_pdf, y_pdf) des numeros de parcelles (PyMuPDF
puis OCR RapidOCR si besoin) aux centroides Lambert-93 issus de
`.workdir/cadastre_groundtruth/cadastre_groundtruth.json`, estime une
affine PDF→L93, derive une BBox WGS84 et la compare a la BBox V1.

Usage :
  py scripts/parcel_text_calibrator.py
  py scripts/parcel_text_calibrator.py --pdf data/Reponse_ENEDIS-....pdf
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

import cv2
import numpy as np

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz  # type: ignore

from pyproj import Transformer

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GT = ROOT / ".workdir" / "cadastre_groundtruth" / "cadastre_groundtruth.json"
DEFAULT_OUT = ROOT / ".workdir" / "parcel_text_calibrator"
OCR_DPI = 220
MIN_OCR_CONF = 0.55
RANSAC_THRESH_M = 8.0  # seuil RANSAC en metres (espace L93)


# ---------------------------------------------------------------------------
# Structures
# ---------------------------------------------------------------------------

@dataclass
class ParcelTruth:
    numero: str
    section: str
    id: str
    x_l93: float
    y_l93: float
    lon: float
    lat: float


@dataclass
class LabelHit:
    numero: str
    page: int  # 1-based
    x_pdf: float
    y_pdf: float
    source: str  # "pymupdf" | "ocr"
    confidence: float
    raw_text: str = ""


@dataclass
class Gcp:
    numero: str
    page: int
    x_pdf: float
    y_pdf: float
    x_l93: float
    y_l93: float
    source: str
    confidence: float
    residual_m: float | None = None
    inlier: bool = True


@dataclass
class CalibReport:
    pdf: str
    groundtruth: str
    n_parcels_gt: int
    n_labels_found: int
    n_gcps: int
    n_inliers: int
    method: str
    rms_m: float | None
    rms_inliers_m: float | None
    affine_2x3: list[list[float]] | None
    meters_per_point: float | None
    rotation_deg: float | None
    page_used: int | None
    bounds_v1_wgs84: dict[str, float] | None
    bounds_parcel_wgs84: dict[str, float] | None
    center_shift_m: dict[str, float] | None
    alignment_gain: dict[str, Any] | None
    target_hits: list[dict] = field(default_factory=list)
    gcps: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------

def _find_enedis_pdf(root: Path) -> Path | None:
    data = root / "data"
    cands = sorted(data.glob("*ENEDIS*.pdf")) + sorted(data.glob("*Enedis*.pdf"))
    return cands[0] if cands else None


def _load_v1_bounds(root: Path) -> dict[str, float] | None:
    paths = [
        root / ".workdir" / "test_cadastre_match" / "enedis" / "plan_de_synthese_assemble.json",
        root / ".workdir" / "cadastre_matcher" / "enedis" / "plan_de_synthese_assemble.json",
    ]
    for p in paths:
        if not p.is_file():
            continue
        raw = json.loads(p.read_text(encoding="utf-8"))
        b = raw.get("bounds_wgs84") or raw.get("bounds")
        if b and all(k in b for k in ("west", "south", "east", "north")):
            return {
                "west": float(b["west"]),
                "south": float(b["south"]),
                "east": float(b["east"]),
                "north": float(b["north"]),
            }
    return None


def _parcel_from_dict(p: dict) -> ParcelTruth:
    c = p.get("centroid_l93") or {}
    w = p.get("centroid_wgs84") or {}
    num = str(p.get("numero") or "").strip()
    return ParcelTruth(
        numero=num,
        section=str(p.get("section") or ""),
        id=str(p.get("id") or num),
        x_l93=float(c["x"]),
        y_l93=float(c["y"]),
        lon=float(w.get("longitude") or w.get("lon") or 0.0),
        lat=float(w.get("latitude") or w.get("lat") or 0.0),
    )


def load_groundtruth(
    path: Path,
) -> tuple[dict[str, list[ParcelTruth]], list[str], dict]:
    """Retourne numero -> liste de parcelles (ambiguite section possible)."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    parcels_raw: list[dict] = list(raw.get("all_parcels") or [])
    if not parcels_raw:
        parcels_raw = list(raw.get("targets_found") or [])

    by_num: dict[str, list[ParcelTruth]] = {}
    seen_ids: set[str] = set()
    for p in list(parcels_raw) + list(raw.get("targets_found") or []):
        pt = _parcel_from_dict(p)
        if not pt.numero or pt.id in seen_ids:
            continue
        seen_ids.add(pt.id)
        by_num.setdefault(pt.numero, []).append(pt)

    targets = [str(t) for t in (raw.get("targets_requested") or ["0723", "0034", "0638"])]
    return by_num, targets, raw


def _norm_numero(text: str) -> list[str]:
    """Extrait des candidats numero de parcelle (4 digits, zero-pad)."""
    out: list[str] = []
    digits = re.sub(r"\D", "", text)
    for m in re.findall(r"\d{3,4}", text):
        if len(m) == 3:
            out.append(m.zfill(4))
        elif len(m) == 4:
            out.append(m)
    if len(digits) == 3:
        out.append(digits.zfill(4))
    elif len(digits) == 4:
        out.append(digits)
    # dedup preserve order
    seen: set[str] = set()
    uniq: list[str] = []
    for n in out:
        if n not in seen:
            seen.add(n)
            uniq.append(n)
    return uniq


# ---------------------------------------------------------------------------
# Detection labels
# ---------------------------------------------------------------------------

def find_labels_pymupdf(
    doc: fitz.Document,
    wanted: Iterable[str],
) -> list[LabelHit]:
    """
    Recherche texte vectoriel. Uniquement formes 4 chiffres (zero-pad)
    pour eviter les faux positifs du type search_for("34") dans "Z=68.34".
    """
    wanted_set = {str(n).zfill(4) for n in wanted}
    hits: list[LabelHit] = []
    for pi in range(len(doc)):
        page = doc[pi]
        for num in sorted(wanted_set):
            try:
                rects = page.search_for(num)
            except Exception:
                rects = []
            for r in rects:
                # Rejeter les hits trop larges (souvent un bloc texte)
                if (r.x1 - r.x0) > 40 or (r.y1 - r.y0) > 24:
                    continue
                hits.append(
                    LabelHit(
                        numero=num,
                        page=pi + 1,
                        x_pdf=(r.x0 + r.x1) / 2.0,
                        y_pdf=(r.y0 + r.y1) / 2.0,
                        source="pymupdf",
                        confidence=1.0,
                        raw_text=num,
                    )
                )
        for w in page.get_text("words"):
            raw = str(w[4]).strip()
            # Mot entier = numero (ou zero-pad exact)
            cand = raw if re.fullmatch(r"\d{3,4}", raw) else None
            if cand is None:
                continue
            num = cand.zfill(4)
            if num not in wanted_set:
                continue
            hits.append(
                LabelHit(
                    numero=num,
                    page=pi + 1,
                    x_pdf=(float(w[0]) + float(w[2])) / 2.0,
                    y_pdf=(float(w[1]) + float(w[3])) / 2.0,
                    source="pymupdf",
                    confidence=0.95,
                    raw_text=raw,
                )
            )
    return hits


def find_labels_ocr(
    doc: fitz.Document,
    wanted: Iterable[str],
    *,
    dpi: int = OCR_DPI,
    pages: list[int] | None = None,
    min_conf: float = MIN_OCR_CONF,
) -> list[LabelHit]:
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("rapidocr-onnxruntime requis pour le fallback OCR") from exc

    wanted_set = {str(n).zfill(4) for n in wanted}
    ocr = RapidOCR()
    zoom = dpi / 72.0
    hits: list[LabelHit] = []

    page_indices = pages if pages is not None else list(range(len(doc)))
    for pi in page_indices:
        if pi < 0 or pi >= len(doc):
            continue
        page = doc[pi]
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
        if pix.n == 4:
            bgr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
        elif pix.n == 1:
            bgr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        else:
            bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

        # Zone carte : ignore souvent la legende gauche (~15 %)
        x0 = int(pix.w * 0.12)
        crop = bgr[:, x0:]
        res, _ = ocr(crop)
        for item in res or []:
            box, text, conf = item[0], str(item[1]), float(item[2])
            if conf < min_conf:
                continue
            # Exiger un label essentiellement numerique (evite Zd=68.34 → 6834)
            compact = re.sub(r"[\s.\-_/]", "", text)
            if not re.fullmatch(r"\d{3,4}", compact):
                continue
            for num in _norm_numero(text):
                if num not in wanted_set:
                    continue
                xs = [float(p[0]) for p in box]
                ys = [float(p[1]) for p in box]
                cx = (min(xs) + max(xs)) / 2.0 + x0
                cy = (min(ys) + max(ys)) / 2.0
                hits.append(
                    LabelHit(
                        numero=num,
                        page=pi + 1,
                        x_pdf=cx / zoom,
                        y_pdf=cy / zoom,
                        source="ocr",
                        confidence=conf,
                        raw_text=text,
                    )
                )
    return hits


def dedupe_labels(hits: list[LabelHit]) -> list[LabelHit]:
    """Garde le meilleur label par (page, numero)."""
    best: dict[tuple[int, str], LabelHit] = {}
    for h in hits:
        key = (h.page, h.numero)
        prev = best.get(key)
        # Preferer pymupdf, puis confiance
        score = (1 if h.source == "pymupdf" else 0, h.confidence)
        if prev is None:
            best[key] = h
            continue
        prev_score = (1 if prev.source == "pymupdf" else 0, prev.confidence)
        if score > prev_score:
            best[key] = h
    return list(best.values())


def build_gcps(
    hits: list[LabelHit],
    by_num: dict[str, list[ParcelTruth]],
) -> list[Gcp]:
    """
    Associe labels → centroides. Si plusieurs sections partagent un numero,
    on garde toutes les hypotheses et on desambiguise apres un 1er fit.
    Pour l'instant : prendre la parcelle unique, sinon la 1re et marquer
    pour raffinement spatial.
    """
    gcps: list[Gcp] = []
    ambiguous: list[tuple[LabelHit, list[ParcelTruth]]] = []
    for h in hits:
        cands = by_num.get(h.numero) or []
        if not cands:
            continue
        if len(cands) == 1:
            t = cands[0]
            gcps.append(
                Gcp(
                    numero=h.numero,
                    page=h.page,
                    x_pdf=h.x_pdf,
                    y_pdf=h.y_pdf,
                    x_l93=t.x_l93,
                    y_l93=t.y_l93,
                    source=h.source,
                    confidence=h.confidence,
                )
            )
        else:
            ambiguous.append((h, cands))

    if not ambiguous:
        return gcps

    # Fit provisoire sur uniques, puis choisir le centroide le plus proche
    if len(gcps) >= 3:
        src = np.float64([[g.x_pdf, g.y_pdf] for g in gcps])
        dst = np.float64([[g.x_l93, g.y_l93] for g in gcps])
        A, _, _ = fit_affine(src, dst)
    else:
        A = None

    for h, cands in ambiguous:
        if A is not None:
            px, py = apply_affine(A, h.x_pdf, h.y_pdf)
            t = min(cands, key=lambda c: hypot2(c.x_l93 - px, c.y_l93 - py))
        else:
            t = cands[0]
        gcps.append(
            Gcp(
                numero=h.numero,
                page=h.page,
                x_pdf=h.x_pdf,
                y_pdf=h.y_pdf,
                x_l93=t.x_l93,
                y_l93=t.y_l93,
                source=h.source,
                confidence=h.confidence * 0.9,
            )
        )
    return gcps


def hypot2(dx: float, dy: float) -> float:
    return dx * dx + dy * dy


def pick_best_page(hits: list[LabelHit], targets: list[str]) -> int | None:
    if not hits:
        return None
    by_page: dict[int, list[LabelHit]] = {}
    for h in hits:
        by_page.setdefault(h.page, []).append(h)
    target_set = {t.zfill(4) for t in targets}

    def key(page: int) -> tuple:
        hs = by_page[page]
        n_targets = len({h.numero for h in hs if h.numero in target_set})
        return (n_targets, len(hs), -page)

    return max(by_page.keys(), key=key)


# ---------------------------------------------------------------------------
# Affine PDF → L93
# ---------------------------------------------------------------------------

def fit_affine(
    src_xy: np.ndarray,
    dst_xy: np.ndarray,
    ransac_thresh: float = RANSAC_THRESH_M,
) -> tuple[np.ndarray | None, np.ndarray | None, float | None]:
    """
    Affine 2x3 : [X,Y]_L93 = A @ [x_pdf, y_pdf, 1].
    Retourne (A, inlier_mask, rms_all_m).
    """
    n = len(src_xy)
    if n < 2:
        return None, None, None

    if n == 2:
        p0, p1 = src_xy[0], src_xy[1]
        q0, q1 = dst_xy[0], dst_xy[1]
        vp = p1 - p0
        vq = q1 - q0
        lp = float(np.hypot(vp[0], vp[1]))
        lq = float(np.hypot(vq[0], vq[1]))
        if lp < 1e-9:
            return None, None, None
        scale = lq / lp
        ang = math.atan2(float(vq[1]), float(vq[0])) - math.atan2(float(vp[1]), float(vp[0]))
        best_A = None
        best_rms = 1e18
        for mirror in (1.0, -1.0):
            c, s = math.cos(ang) * scale, math.sin(ang) * scale
            a, b = c, -s * mirror
            d, e = s, c * mirror
            tx = float(q0[0] - (a * p0[0] + b * p0[1]))
            ty = float(q0[1] - (d * p0[0] + e * p0[1]))
            A = np.array([[a, b, tx], [d, e, ty]], dtype=np.float64)
            pred = apply_affine_batch(A, src_xy)
            rms = float(np.sqrt(np.mean(np.sum((pred - dst_xy) ** 2, axis=1))))
            if rms < best_rms:
                best_rms, best_A = rms, A
        mask = np.ones(n, dtype=bool)
        return best_A, mask, best_rms

    src = src_xy.reshape(-1, 1, 2).astype(np.float32)
    dst = dst_xy.reshape(-1, 1, 2).astype(np.float32)
    # Seuil en metres dans l'espace destination
    M, inliers = cv2.estimateAffinePartial2D(
        src,
        dst,
        method=cv2.RANSAC,
        ransacReprojThreshold=float(ransac_thresh),
        maxIters=5000,
        confidence=0.995,
    )
    if M is None:
        # fallback LSTSQ
        ones = np.ones((n, 1), dtype=np.float64)
        X = np.hstack([src_xy.astype(np.float64), ones])
        Ax, _, _, _ = np.linalg.lstsq(X, dst_xy[:, 0], rcond=None)
        Ay, _, _, _ = np.linalg.lstsq(X, dst_xy[:, 1], rcond=None)
        A = np.vstack([Ax, Ay])
        pred = apply_affine_batch(A, src_xy)
        rms = float(np.sqrt(np.mean(np.sum((pred - dst_xy) ** 2, axis=1))))
        return A, np.ones(n, dtype=bool), rms

    mask = inliers.ravel().astype(bool) if inliers is not None else np.ones(n, dtype=bool)
    if int(mask.sum()) >= 3:
        M2, inl2 = cv2.estimateAffine2D(
            src[mask],
            dst[mask],
            method=cv2.RANSAC,
            ransacReprojThreshold=float(ransac_thresh),
            maxIters=5000,
            confidence=0.995,
        )
        if M2 is not None:
            M = M2
            if inl2 is not None:
                # remap inliers to full set
                full = np.zeros(n, dtype=bool)
                idx = np.where(mask)[0]
                sub = inl2.ravel().astype(bool)
                full[idx[sub]] = True
                if int(full.sum()) >= 3:
                    mask = full

    A = np.asarray(M, dtype=np.float64)
    pred = apply_affine_batch(A, src_xy)
    rms = float(np.sqrt(np.mean(np.sum((pred - dst_xy) ** 2, axis=1))))
    return A, mask, rms


def apply_affine_batch(A: np.ndarray, pts: np.ndarray) -> np.ndarray:
    hom = np.hstack([pts.astype(np.float64), np.ones((len(pts), 1))])
    return (A @ hom.T).T


def apply_affine(A: np.ndarray, x: float, y: float) -> tuple[float, float]:
    return (
        float(A[0, 0] * x + A[0, 1] * y + A[0, 2]),
        float(A[1, 0] * x + A[1, 1] * y + A[1, 2]),
    )


def affine_metrics(A: np.ndarray) -> tuple[float, float]:
    mpp = 0.5 * (
        math.hypot(float(A[0, 0]), float(A[1, 0]))
        + math.hypot(float(A[0, 1]), float(A[1, 1]))
    )
    rot = math.degrees(math.atan2(float(A[1, 0]), float(A[0, 0])))
    return mpp, rot


# ---------------------------------------------------------------------------
# BBox / comparaison V1
# ---------------------------------------------------------------------------

_TO_WGS84 = Transformer.from_crs("EPSG:2154", "EPSG:4326", always_xy=True)
_TO_L93 = Transformer.from_crs("EPSG:4326", "EPSG:2154", always_xy=True)


def l93_to_wgs84(x: float, y: float) -> tuple[float, float]:
    lon, lat = _TO_WGS84.transform(x, y)
    return float(lon), float(lat)


def wgs84_to_l93(lon: float, lat: float) -> tuple[float, float]:
    x, y = _TO_L93.transform(lon, lat)
    return float(x), float(y)


def bounds_from_l93_corners(corners: list[tuple[float, float]]) -> dict[str, float]:
    lons, lats = [], []
    for x, y in corners:
        lon, lat = l93_to_wgs84(x, y)
        lons.append(lon)
        lats.append(lat)
    return {
        "west": min(lons),
        "south": min(lats),
        "east": max(lons),
        "north": max(lats),
    }


def bounds_center_l93(b: dict[str, float]) -> tuple[float, float]:
    clon = 0.5 * (b["west"] + b["east"])
    clat = 0.5 * (b["south"] + b["north"])
    return wgs84_to_l93(clon, clat)


def map_frame_pdf(page: fitz.Page, labels: list[LabelHit]) -> tuple[float, float, float, float]:
    """
    Emprise PDF utile (x0,y0,x1,y1) : bbox des labels + marge,
    bornee a la zone carte (droite de la legende).
    """
    pr = page.rect
    if labels:
        xs = [h.x_pdf for h in labels]
        ys = [h.y_pdf for h in labels]
        pad_x = max(40.0, 0.08 * (max(xs) - min(xs) + 1))
        pad_y = max(40.0, 0.08 * (max(ys) - min(ys) + 1))
        x0 = max(pr.x0 + 0.10 * pr.width, min(xs) - pad_x)
        x1 = min(pr.x1 - 5.0, max(xs) + pad_x)
        y0 = max(pr.y0 + 5.0, min(ys) - pad_y)
        y1 = min(pr.y1 - 5.0, max(ys) + pad_y)
    else:
        x0, y0 = pr.x0 + 0.15 * pr.width, pr.y0 + 0.05 * pr.height
        x1, y1 = pr.x1 - 0.02 * pr.width, pr.y1 - 0.08 * pr.height
    return float(x0), float(y0), float(x1), float(y1)


def residual_under_v1(
    gcps: list[Gcp],
    bounds_v1: dict[str, float],
    page_rect: fitz.Rect,
    frame: tuple[float, float, float, float],
) -> float | None:
    """
    RMS (m) si on force une affine PDF-frame → BBox V1 (hypoth. V1).
    Mesure le gain : RMS_parcel vs RMS_v1 sur les memes GCP.
    """
    if len(gcps) < 2:
        return None
    x0, y0, x1, y1 = frame
    # Coins PDF frame → coins L93 de V1
    v1_corners_l93 = [
        wgs84_to_l93(bounds_v1["west"], bounds_v1["north"]),  # NW
        wgs84_to_l93(bounds_v1["east"], bounds_v1["north"]),  # NE
        wgs84_to_l93(bounds_v1["east"], bounds_v1["south"]),  # SE
        wgs84_to_l93(bounds_v1["west"], bounds_v1["south"]),  # SW
    ]
    pdf_corners = np.float64(
        [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    )
    dst = np.float64(v1_corners_l93)
    A, mask, _ = fit_affine(pdf_corners, dst, ransac_thresh=50.0)
    if A is None:
        return None
    src = np.float64([[g.x_pdf, g.y_pdf] for g in gcps])
    true = np.float64([[g.x_l93, g.y_l93] for g in gcps])
    pred = apply_affine_batch(A, src)
    return float(np.sqrt(np.mean(np.sum((pred - true) ** 2, axis=1))))


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def calibrate_pdf(
    pdf_path: Path,
    gt_path: Path,
    *,
    ocr_pages: list[int] | None = None,
    force_ocr: bool = False,
) -> CalibReport:
    by_num, targets, _raw = load_groundtruth(gt_path)
    wanted = list(by_num.keys())
    n_parcels_gt = sum(len(v) for v in by_num.values())
    notes: list[str] = []

    doc = fitz.open(pdf_path)
    try:
        pymu_hits = find_labels_pymupdf(doc, wanted)
        notes.append(f"PyMuPDF: {len(pymu_hits)} hit(s) brut(s)")

        need_ocr = force_ocr or len(dedupe_labels(pymu_hits)) < 3
        ocr_hits: list[LabelHit] = []
        if need_ocr:
            # Priorite pages de situation / overview (souvent page 8 Enedis)
            if ocr_pages is None:
                # pages 1-based candidates : 7..12 puis toutes
                guess = [i for i in range(6, min(14, len(doc)))]
                if not guess:
                    guess = list(range(len(doc)))
                ocr_pages = guess
            notes.append(f"OCR RapidOCR pages {[p+1 for p in ocr_pages]} @ {OCR_DPI} dpi")
            ocr_hits = find_labels_ocr(doc, wanted, pages=ocr_pages)
            notes.append(f"OCR: {len(ocr_hits)} hit(s) brut(s)")

        all_hits = dedupe_labels(pymu_hits + ocr_hits)
        page_best = pick_best_page(all_hits, targets)
        if page_best is None:
            return CalibReport(
                pdf=str(pdf_path),
                groundtruth=str(gt_path),
                n_parcels_gt=n_parcels_gt,
                n_labels_found=0,
                n_gcps=0,
                n_inliers=0,
                method="none",
                rms_m=None,
                rms_inliers_m=None,
                affine_2x3=None,
                meters_per_point=None,
                rotation_deg=None,
                page_used=None,
                bounds_v1_wgs84=_load_v1_bounds(ROOT),
                bounds_parcel_wgs84=None,
                center_shift_m=None,
                alignment_gain=None,
                notes=notes + ["Aucun label de parcelle trouve (texte PDF ni OCR)."],
            )

        page_hits = [h for h in all_hits if h.page == page_best]
        gcps = build_gcps(page_hits, by_num)

        if len(gcps) < 2:
            return CalibReport(
                pdf=str(pdf_path),
                groundtruth=str(gt_path),
                n_parcels_gt=n_parcels_gt,
                n_labels_found=len(page_hits),
                n_gcps=len(gcps),
                n_inliers=0,
                method="insufficient_gcp",
                rms_m=None,
                rms_inliers_m=None,
                affine_2x3=None,
                meters_per_point=None,
                rotation_deg=None,
                page_used=page_best,
                bounds_v1_wgs84=_load_v1_bounds(ROOT),
                bounds_parcel_wgs84=None,
                center_shift_m=None,
                alignment_gain=None,
                notes=notes + [f"Trop peu de GCP sur page {page_best} ({len(gcps)})."],
            )

        src = np.float64([[g.x_pdf, g.y_pdf] for g in gcps])
        dst = np.float64([[g.x_l93, g.y_l93] for g in gcps])
        A, mask, rms_all = fit_affine(src, dst)
        if A is None or mask is None:
            notes.append("Echec estimation affine")
            return CalibReport(
                pdf=str(pdf_path),
                groundtruth=str(gt_path),
                n_parcels_gt=n_parcels_gt,
                n_labels_found=len(page_hits),
                n_gcps=len(gcps),
                n_inliers=0,
                method="affine_failed",
                rms_m=None,
                rms_inliers_m=None,
                affine_2x3=None,
                meters_per_point=None,
                rotation_deg=None,
                page_used=page_best,
                bounds_v1_wgs84=_load_v1_bounds(ROOT),
                bounds_parcel_wgs84=None,
                center_shift_m=None,
                alignment_gain=None,
                notes=notes,
            )

        pred = apply_affine_batch(A, src)
        residuals = np.sqrt(np.sum((pred - dst) ** 2, axis=1))
        for i, g in enumerate(gcps):
            g.residual_m = float(residuals[i])
            g.inlier = bool(mask[i])

        inlier_res = residuals[mask]
        rms_inl = float(np.sqrt(np.mean(inlier_res**2))) if len(inlier_res) else None
        mpp, rot = affine_metrics(A)

        page = doc[page_best - 1]
        frame = map_frame_pdf(page, page_hits)
        x0, y0, x1, y1 = frame
        corner_pdf = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        corner_l93 = [apply_affine(A, x, y) for x, y in corner_pdf]
        bounds_parcel = bounds_from_l93_corners(corner_l93)

        bounds_v1 = _load_v1_bounds(ROOT)
        center_shift = None
        gain: dict[str, Any] | None = None
        if bounds_v1:
            cx_p, cy_p = bounds_center_l93(bounds_parcel)
            cx_v, cy_v = bounds_center_l93(bounds_v1)
            dx, dy = cx_p - cx_v, cy_p - cy_v
            center_shift = {
                "east_m": dx,
                "north_m": dy,
                "distance_m": math.hypot(dx, dy),
            }
            rms_v1 = residual_under_v1(gcps, bounds_v1, page.rect, frame)
            gain = {
                "rms_parcel_m": rms_inl if rms_inl is not None else rms_all,
                "rms_v1_hypothesis_m": rms_v1,
                "gain_m": (None if rms_v1 is None or rms_inl is None else float(rms_v1 - rms_inl)),
                "gain_pct": (
                    None
                    if rms_v1 is None or rms_inl is None or rms_v1 < 1e-9
                    else float(100.0 * (rms_v1 - rms_inl) / rms_v1)
                ),
            }

        target_hits = []
        tset = {t.zfill(4) for t in targets}
        for g in gcps:
            if g.numero in tset:
                target_hits.append(
                    {
                        "numero": g.numero,
                        "page": g.page,
                        "x_pdf": g.x_pdf,
                        "y_pdf": g.y_pdf,
                        "x_l93": g.x_l93,
                        "y_l93": g.y_l93,
                        "source": g.source,
                        "confidence": g.confidence,
                        "residual_m": g.residual_m,
                        "inlier": g.inlier,
                    }
                )
        missing = sorted(tset - {g.numero for g in gcps})
        if missing:
            notes.append(f"Cibles non trouvees sur page {page_best}: {', '.join(missing)}")

        method = "pymupdf" if all(g.source == "pymupdf" for g in gcps) else (
            "ocr" if all(g.source == "ocr" for g in gcps) else "pymupdf+ocr"
        )

        return CalibReport(
            pdf=str(pdf_path),
            groundtruth=str(gt_path),
            n_parcels_gt=n_parcels_gt,
            n_labels_found=len(page_hits),
            n_gcps=len(gcps),
            n_inliers=int(mask.sum()),
            method=method,
            rms_m=float(rms_all) if rms_all is not None else None,
            rms_inliers_m=rms_inl,
            affine_2x3=A.tolist(),
            meters_per_point=mpp,
            rotation_deg=rot,
            page_used=page_best,
            bounds_v1_wgs84=bounds_v1,
            bounds_parcel_wgs84=bounds_parcel,
            center_shift_m=center_shift,
            alignment_gain=gain,
            target_hits=target_hits,
            gcps=[asdict(g) for g in gcps],
            notes=notes,
        )
    finally:
        doc.close()


def print_report(rep: CalibReport) -> None:
    print("=" * 72)
    print(" PARCEL TEXT CALIBRATOR")
    print("=" * 72)
    print(f"PDF          : {Path(rep.pdf).name}")
    print(f"Ground truth : {Path(rep.groundtruth).name} ({rep.n_parcels_gt} parcelles)")
    print(f"Methode      : {rep.method}")
    print(f"Page utilisee: {rep.page_used}")
    print(f"Labels       : {rep.n_labels_found}  |  GCP : {rep.n_gcps}  |  inliers : {rep.n_inliers}")
    if rep.rms_inliers_m is not None:
        print(f"RMS inliers  : {rep.rms_inliers_m:.3f} m")
    if rep.rms_m is not None:
        print(f"RMS tous GCP : {rep.rms_m:.3f} m")
    if rep.meters_per_point is not None:
        print(f"Echelle      : {rep.meters_per_point:.4f} m/pt PDF  |  rot={rep.rotation_deg:.2f}°")

    if rep.target_hits:
        print("\nCibles :")
        for t in rep.target_hits:
            print(
                f"  {t['numero']:>4}  page={t['page']}  "
                f"pdf=({t['x_pdf']:.1f},{t['y_pdf']:.1f})  "
                f"L93=({t['x_l93']:.2f},{t['y_l93']:.2f})  "
                f"res={t['residual_m']:.2f} m  [{t['source']}]"
            )

    if rep.bounds_v1_wgs84 and rep.bounds_parcel_wgs84:
        v1, bp = rep.bounds_v1_wgs84, rep.bounds_parcel_wgs84
        print("\nBBox V1 WGS84     : "
              f"W={v1['west']:.6f} S={v1['south']:.6f} E={v1['east']:.6f} N={v1['north']:.6f}")
        print("BBox parcel WGS84 : "
              f"W={bp['west']:.6f} S={bp['south']:.6f} E={bp['east']:.6f} N={bp['north']:.6f}")
    if rep.center_shift_m:
        cs = rep.center_shift_m
        print(
            f"Decalage centres  : dE={cs['east_m']:+.2f} m  dN={cs['north_m']:+.2f} m  "
            f"|d|={cs['distance_m']:.2f} m"
        )
    if rep.alignment_gain:
        g = rep.alignment_gain
        print("\nGain d'alignement (RMS labels→centroides) :")
        print(f"  RMS hypothese V1 : {g.get('rms_v1_hypothesis_m')}")
        print(f"  RMS parcel affine: {g.get('rms_parcel_m')}")
        if g.get("gain_m") is not None:
            print(f"  Gain             : {g['gain_m']:+.3f} m  ({g['gain_pct']:+.1f} %)")

    if rep.notes:
        print("\nNotes :")
        for n in rep.notes:
            print(f"  - {n}")
    print("=" * 72)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Recalage PDF via numeros de parcelles")
    ap.add_argument("--pdf", type=Path, default=None, help="PDF Enedis (auto si omit)")
    ap.add_argument("--groundtruth", type=Path, default=DEFAULT_GT)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument(
        "--ocr-pages",
        type=str,
        default=None,
        help="Pages 1-based separees par des virgules (ex: 8,9)",
    )
    ap.add_argument("--force-ocr", action="store_true")
    args = ap.parse_args(argv)

    pdf = args.pdf or _find_enedis_pdf(ROOT)
    if pdf is None or not pdf.is_file():
        print("PDF Enedis introuvable (passe --pdf).", file=sys.stderr)
        return 1
    if not args.groundtruth.is_file():
        print(
            f"Ground truth manquant: {args.groundtruth}\n"
            "Lance d'abord: py scripts/test_cadastre_api_groundtruth.py",
            file=sys.stderr,
        )
        return 1

    ocr_pages = None
    if args.ocr_pages:
        ocr_pages = [int(x.strip()) - 1 for x in args.ocr_pages.split(",") if x.strip()]

    print(f"PDF : {pdf}")
    print(f"GT  : {args.groundtruth}")
    rep = calibrate_pdf(
        pdf,
        args.groundtruth,
        ocr_pages=ocr_pages,
        force_ocr=args.force_ocr,
    )
    print_report(rep)

    args.out.mkdir(parents=True, exist_ok=True)
    out_json = args.out / "parcel_text_calib.json"
    out_json.write_text(
        json.dumps(rep.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nExport : {out_json}")
    return 0 if rep.n_inliers >= 2 and rep.rms_inliers_m is not None else 2


if __name__ == "__main__":
    raise SystemExit(main())
