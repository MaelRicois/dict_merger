#!/usr/bin/env python3
"""
Deep Matching IA (LoFTR / Kornia) : recalage plan DICT ↔ cadastre IGN.

Ignore styles graphiques, couleurs et textes en matchant la structure
spatiale profonde (LoFTR outdoor).

Le decalage n'est applique que si :
  - inliers RANSAC >= 5
  - |rotation| <= 5°
  - RMSE residuelle RANSAC < 4 px

Usage :
  from ai_matcher import recalibrer_loftr, refine_enedis_assemble_bbox
  bbox2, info = recalibrer_loftr(plan_bgr, bbox_wgs84)
  refine_enedis_assemble_bbox(export_dir)  # pipeline Enedis

  py scripts/ai_matcher.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from align_cadastre import shift_bounds
from cadastre_matcher import (
    _bbox_meters_per_pixel,
    _load_image_unicode,
    _normalize_bbox,
    fetch_cadastre_reference,
)

DEFAULT_SIZE = 1400
CONF_MATCH = 0.5
# Seuils de securite : le decalage n'est applique que si TOUS sont respectes.
MIN_INLIERS = 5
MAX_ROTATION_DEG = 5.0
RANSAC_RESIDUAL_MAX_PX = 4.0
MAX_SHIFT_M = 60.0


@dataclass
class LoFTRResult:
    ok: bool
    method: str = "loftr_outdoor"
    dx_m: float = 0.0  # Est positif
    dy_m: float = 0.0  # Nord positif
    dtheta_deg: float = 0.0
    n_matches: int = 0
    n_inliers: int = 0
    ransac_rmse_px: float = 0.0
    mean_confidence: float = 0.0
    score: float = 0.0
    bounds_wgs84: dict | None = None
    debug_path: str | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def _to_gray_u8(image: np.ndarray) -> np.ndarray:
    if image is None or image.size == 0:
        raise ValueError("image vide")
    if image.ndim == 2:
        gray = image
    elif image.shape[2] == 4:
        bgr = image[:, :, :3].copy()
        alpha = image[:, :, 3]
        bgr[alpha < 8] = (255, 255, 255)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return gray


def apply_clahe(
    gray: np.ndarray,
    clip_limit: float = 2.5,
    tile_grid: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Egalisation adaptative pour faire ressortir les contours de batis."""
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tile_grid)
    return clahe.apply(gray)


def resize_pair_preserve_aspect(
    gray0: np.ndarray,
    gray1: np.ndarray,
    max_side: int = DEFAULT_SIZE,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Redimensionne les deux images au meme (W,H) en preservant le ratio
    (grand cote = max_side, sans deformation ni pad carre).
    Dimensions alignees sur des multiples de 8 (LoFTR).
    """
    h0, w0 = gray0.shape[:2]
    scale = float(max_side) / float(max(h0, w0))
    nw = max(8, int(round(w0 * scale)))
    nh = max(8, int(round(h0 * scale)))
    nw = max(8, (nw // 8) * 8)
    nh = max(8, (nh // 8) * 8)
    # Recalcule le scale effectif (moyenne)
    scale_eff = 0.5 * (nw / float(w0) + nh / float(h0))
    out0 = cv2.resize(gray0, (nw, nh), interpolation=cv2.INTER_AREA)
    out1 = cv2.resize(gray1, (nw, nh), interpolation=cv2.INTER_AREA)
    return out0, out1, float(scale_eff)


def letterbox_gray(
    gray: np.ndarray,
    size: int = DEFAULT_SIZE,
) -> tuple[np.ndarray, float, int, int]:
    """
    Redimensionne en conservant le ratio, pad centre vers size×size.
    Conserve pour compat ; preferer resize_pair_preserve_aspect (moins de RAM).
    """
    h, w = gray.shape[:2]
    scale = float(size) / float(max(h, w))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((size, size), 255, dtype=np.uint8)
    pad_x = (size - nw) // 2
    pad_y = (size - nh) // 2
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
    return canvas, scale, pad_x, pad_y


def to_loftr_tensor(gray_u8: np.ndarray, device: str):
    """uint8 HxW → tenseur Bx1xHxW float [0,1] sur device."""
    import torch

    t = torch.from_numpy(gray_u8.astype(np.float32) / 255.0)
    t = t.unsqueeze(0).unsqueeze(0).to(device)
    return t


# ---------------------------------------------------------------------------
# LoFTR matching
# ---------------------------------------------------------------------------

_LOFTR_CACHE: dict[str, Any] = {}


def get_loftr(device: str = "cpu"):
    """Singleton LoFTR outdoor (telecharge les poids au 1er appel)."""
    key = f"loftr_{device}"
    if key in _LOFTR_CACHE:
        return _LOFTR_CACHE[key]
    try:
        import torch
        from kornia.feature import LoFTR
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch + Kornia requis : pip install torch kornia"
        ) from exc

    matcher = LoFTR(pretrained="outdoor")
    matcher = matcher.to(device).eval()
    _LOFTR_CACHE[key] = matcher
    return matcher


def run_loftr(
    gray0: np.ndarray,
    gray1: np.ndarray,
    *,
    conf_thr: float = CONF_MATCH,
    device: str | None = None,
) -> dict[str, Any]:
    """
    Match LoFTR entre gray0 (plan) et gray1 (IGN).
    Images deja en size×size uint8.
    """
    import torch

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    matcher = get_loftr(device)
    t0 = to_loftr_tensor(gray0, device)
    t1 = to_loftr_tensor(gray1, device)

    with torch.inference_mode():
        out = matcher({"image0": t0, "image1": t1})

    mk0 = out["keypoints0"].detach().cpu().numpy()
    mk1 = out["keypoints1"].detach().cpu().numpy()
    conf = out["confidence"].detach().cpu().numpy()

    keep = conf >= float(conf_thr)
    return {
        "keypoints0": mk0[keep],
        "keypoints1": mk1[keep],
        "confidence": conf[keep],
        "n_raw": int(len(conf)),
        "n_kept": int(keep.sum()),
        "device": device,
    }


def estimate_homography(
    pts_plan: np.ndarray,
    pts_ref: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray | None, float, float, float, float]:
    """
    Estime le deplacement plan → reference.
    Preferer affine partielle (translation/rotation) ; fallback homographie ;
    sinon translation mediane des matches.
    Retourne (H_or_None, inlier_mask, dx_px, dy_px, dtheta_deg, rmse_px).
    """
    if len(pts_plan) < 4 or len(pts_ref) < 4:
        return None, None, 0.0, 0.0, 0.0, 0.0

    src = pts_plan.astype(np.float64).reshape(-1, 1, 2)
    dst = pts_ref.astype(np.float64).reshape(-1, 1, 2)

    # 1) Affine partielle (plus stable pour un recalage DICT)
    A, mask_a = cv2.estimateAffinePartial2D(
        src,
        dst,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0,
        maxIters=5000,
        confidence=0.995,
    )
    if A is not None and mask_a is not None:
        inl = mask_a.ravel().astype(bool)
        n_inl = int(inl.sum())
        if n_inl >= 4:
            dx = float(A[0, 2])
            dy = float(A[1, 2])
            dtheta = math.degrees(math.atan2(float(A[1, 0]), float(A[0, 0])))
            scale = math.hypot(float(A[0, 0]), float(A[1, 0]))
            pred = (A @ np.vstack([pts_plan[inl].T, np.ones(n_inl)])).T
            err = np.sqrt(np.sum((pred - pts_ref[inl]) ** 2, axis=1))
            rmse = float(np.sqrt(np.mean(err ** 2)))
            # Rejette affine absurde
            if 0.7 <= scale <= 1.3 and rmse < 50.0 and abs(dtheta) < 25.0:
                H_approx = np.vstack([A, [0.0, 0.0, 1.0]])
                return H_approx, mask_a, dx, dy, dtheta, rmse

    # 2) Homographie complete
    H, mask = cv2.findHomography(
        pts_plan.astype(np.float64),
        pts_ref.astype(np.float64),
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0,
        maxIters=5000,
        confidence=0.995,
    )
    if H is not None and mask is not None:
        inl = mask.ravel().astype(bool)
        n_inl = int(inl.sum())
        if n_inl >= 4:
            ones = np.ones((n_inl, 1), dtype=np.float64)
            proj = (H @ np.hstack([pts_plan[inl], ones]).T).T
            w = proj[:, 2:3]
            if np.all(np.abs(w) > 1e-6):
                xy = proj[:, :2] / w
                err = np.sqrt(np.sum((xy - pts_ref[inl]) ** 2, axis=1))
                rmse = float(np.sqrt(np.mean(err ** 2)))
                dx = float(H[0, 2])
                dy = float(H[1, 2])
                dtheta = math.degrees(math.atan2(float(H[1, 0]), float(H[0, 0])))
                det = float(np.linalg.det(H[:2, :2]))
                if rmse < 50.0 and abs(dtheta) < 25.0 and 0.2 < abs(det) < 5.0:
                    return H, mask, dx, dy, dtheta, rmse

    # 3) Translation mediane (robuste)
    # Utilise les matches les plus confiants implicitement (tous les pts fournis)
    deltas = pts_ref - pts_plan
    dx = float(np.median(deltas[:, 0]))
    dy = float(np.median(deltas[:, 1]))
    resid = deltas - np.array([dx, dy])
    dist = np.sqrt(np.sum(resid ** 2, axis=1))
    inl = dist < 5.0
    if inl.sum() < 3:
        # Assouplit
        thr = float(np.percentile(dist, 40))
        inl = dist <= max(thr, 3.0)
    rmse = float(np.sqrt(np.mean(dist[inl] ** 2))) if inl.any() else float(np.median(dist))
    mask_m = inl.astype(np.uint8).reshape(-1, 1)
    return None, mask_m, dx, dy, 0.0, rmse


# ---------------------------------------------------------------------------
# Debug visuel
# ---------------------------------------------------------------------------

def draw_matches_debug(
    gray0: np.ndarray,
    gray1: np.ndarray,
    pts0: np.ndarray,
    pts1: np.ndarray,
    conf: np.ndarray,
    inlier_mask: np.ndarray | None,
    out_path: Path,
    max_draw: int = 80,
) -> Path:
    """Juxtapose plan | IGN et trace les correspondances LoFTR."""
    h, w = gray0.shape[:2]
    canvas = np.zeros((h, w * 2, 3), dtype=np.uint8)
    canvas[:, :w] = cv2.cvtColor(gray0, cv2.COLOR_GRAY2BGR)
    canvas[:, w:] = cv2.cvtColor(gray1, cv2.COLOR_GRAY2BGR)

    if inlier_mask is not None:
        inl = inlier_mask.ravel().astype(bool)
    else:
        inl = np.ones(len(pts0), dtype=bool)

    # Priorise inliers + forte confiance
    order = np.argsort(-conf)
    drawn = 0
    for i in order:
        if drawn >= max_draw:
            break
        p0 = (int(round(pts0[i, 0])), int(round(pts0[i, 1])))
        p1 = (int(round(pts1[i, 0])) + w, int(round(pts1[i, 1])))
        color = (40, 220, 80) if inl[i] else (80, 80, 220)
        thickness = 1 if not inl[i] else 2
        cv2.circle(canvas, p0, 3, color, -1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, p1, 3, color, -1, lineType=cv2.LINE_AA)
        cv2.line(canvas, p0, p1, color, thickness, lineType=cv2.LINE_AA)
        drawn += 1

    # Legendes
    cv2.putText(
        canvas,
        "Plan DICT",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (240, 240, 240),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Cadastre IGN",
        (w + 12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (240, 240, 240),
        2,
        cv2.LINE_AA,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Ecriture Unicode-safe
    ok, buf = cv2.imencode(".png", canvas)
    if not ok:
        raise RuntimeError("echec encode debug PNG")
    out_path.write_bytes(buf.tobytes())
    return out_path


# ---------------------------------------------------------------------------
# API publique
# ---------------------------------------------------------------------------

def recalibrer_loftr(
    image_crop: np.ndarray,
    bbox_initiale: dict[str, Any],
    *,
    size: int = DEFAULT_SIZE,
    conf_thr: float = CONF_MATCH,
    debug_dir: str | Path | None = None,
    device: str | None = None,
) -> tuple[dict[str, float], LoFTRResult]:
    """
    Recale un raster DICT sur le cadastre IGN via LoFTR.

    Returns
    -------
    (bbox_corrigee, result)
    """
    bbox0 = _normalize_bbox(bbox_initiale)
    notes: list[str] = []

    h0, w0 = image_crop.shape[:2]
    mpp0 = _bbox_meters_per_pixel(bbox0, w0, h0)
    if mpp0 <= 0:
        return dict(bbox0), LoFTRResult(ok=False, notes=["mpp invalide"])

    # Downscale de travail (WMS + LoFTR) avant letterbox — >= size pour netteté
    max_work = max(1600, int(size))
    work_scale = 1.0
    if max(h0, w0) > max_work:
        work_scale = max_work / float(max(h0, w0))
    work_w = max(64, int(round(w0 * work_scale)))
    work_h = max(64, int(round(h0 * work_scale)))
    mpp_work0 = mpp0 / max(work_scale, 1e-9)

    if work_w != w0 or work_h != h0:
        plan_work = cv2.resize(image_crop, (work_w, work_h), interpolation=cv2.INTER_AREA)
    else:
        plan_work = image_crop

    try:
        ref_bgr, ref_bbox, ref_method = fetch_cadastre_reference(
            bbox0, work_w, work_h, pad_m=0.0
        )
        notes.append(f"ref={ref_method}")
    except Exception as exc:
        return dict(bbox0), LoFTRResult(ok=False, notes=[f"WMS: {exc}"])

    if ref_bgr.shape[0] != work_h or ref_bgr.shape[1] != work_w:
        ref_bgr = cv2.resize(ref_bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)

    gray_plan = apply_clahe(_to_gray_u8(plan_work))
    gray_ref = apply_clahe(_to_gray_u8(ref_bgr))
    notes.append("clahe=on")

    # Grand cote = size, ratio preserve (pas de carre 1400² → OOM LoFTR)
    try:
        lb0, lb1, scale0 = resize_pair_preserve_aspect(gray_plan, gray_ref, size)
    except Exception:
        # Fallback letterbox plus petit si besoin
        lb0, scale0, _, _ = letterbox_gray(gray_plan, min(size, 1024))
        lb1, _, _, _ = letterbox_gray(gray_ref, min(size, 1024))
    notes.append(
        f"resize={lb0.shape[1]}x{lb0.shape[0]} (max_side={size}) "
        f"work={work_w}x{work_h} scale={scale0:.4f}"
    )

    try:
        match = run_loftr(lb0, lb1, conf_thr=conf_thr, device=device)
    except RuntimeError as exc:
        # OOM → retente a 1024
        msg = str(exc).lower()
        if "memory" in msg or "allocate" in msg:
            notes.append(f"OOM a {size} → fallback 1024")
            lb0, lb1, scale0 = resize_pair_preserve_aspect(gray_plan, gray_ref, 1024)
            match = run_loftr(lb0, lb1, conf_thr=conf_thr, device=device)
        else:
            return dict(bbox0), LoFTRResult(ok=False, notes=notes + [f"LoFTR: {exc}"])
    except Exception as exc:
        return dict(bbox0), LoFTRResult(ok=False, notes=notes + [f"LoFTR: {exc}"])

    pts0 = match["keypoints0"]
    pts1 = match["keypoints1"]
    conf = match["confidence"]
    notes.append(
        f"matches={match['n_kept']}/{match['n_raw']} device={match['device']}"
    )

    if match["n_kept"] < 4:
        return dict(bbox0), LoFTRResult(
            ok=False,
            n_matches=match["n_kept"],
            notes=notes + ["trop peu de correspondances"],
        )

    H, mask, dx_px, dy_px, dtheta, rmse_px = estimate_homography(pts0, pts1)
    if mask is None:
        return dict(bbox0), LoFTRResult(
            ok=False,
            n_matches=match["n_kept"],
            notes=notes + ["estimation geometrique echouee"],
        )

    n_inl = int(mask.ravel().sum())
    mean_conf = float(np.mean(conf)) if len(conf) else 0.0
    notes.append(f"ransac_rmse={rmse_px:.2f}px")

    # metres / pixel letterbox
    mpp_work = mpp_work0 / max(scale0, 1e-9)

    east_m = dx_px * mpp_work
    north_m = -dy_px * mpp_work

    shift_norm = math.hypot(east_m, north_m)
    score = min(
        1.0,
        0.55 * (n_inl / max(40.0, float(match["n_kept"])))
        + 0.25 * min(1.0, n_inl / 25.0)
        + 0.20 * mean_conf,
    )
    if shift_norm > MAX_SHIFT_M:
        score *= max(0.0, 1.0 - (shift_norm - MAX_SHIFT_M) / MAX_SHIFT_M)
    if abs(dtheta) > MAX_ROTATION_DEG:
        score *= 0.35

    debug_path = None
    if debug_dir is not None:
        dbg = Path(debug_dir)
        dbg.mkdir(parents=True, exist_ok=True)
        debug_path = str(
            draw_matches_debug(
                lb0,
                lb1,
                pts0,
                pts1,
                conf,
                mask,
                dbg / "loftr_matches_debug.png",
            )
        )
        (dbg / "loftr_result.json").write_text(
            json.dumps(
                {
                    "east_m": east_m,
                    "north_m": north_m,
                    "dtheta_deg": dtheta,
                    "dx_px": dx_px,
                    "dy_px": dy_px,
                    "n_inliers": n_inl,
                    "n_matches": match["n_kept"],
                    "ransac_rmse_px": rmse_px,
                    "mean_confidence": mean_conf,
                    "score": score,
                    "mpp_work": mpp_work,
                    "notes": notes,
                    "ref_bbox": ref_bbox,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    # Acceptation stricte (securite pipeline) :
    #   inliers >= 5  AND  |rot| <= 5°  AND  RMSE RANSAC < 4 px
    ok = (
        n_inl >= MIN_INLIERS
        and abs(dtheta) <= MAX_ROTATION_DEG
        and rmse_px < RANSAC_RESIDUAL_MAX_PX
        and shift_norm <= MAX_SHIFT_M
    )
    if not ok:
        reasons: list[str] = []
        if n_inl < MIN_INLIERS:
            reasons.append(f"inliers={n_inl}<{MIN_INLIERS}")
        if abs(dtheta) > MAX_ROTATION_DEG:
            reasons.append(f"|rot|={abs(dtheta):.2f}°>{MAX_ROTATION_DEG}°")
        if rmse_px >= RANSAC_RESIDUAL_MAX_PX:
            reasons.append(f"rmse={rmse_px:.2f}px>={RANSAC_RESIDUAL_MAX_PX}")
        if shift_norm > MAX_SHIFT_M:
            reasons.append(f"|shift|={shift_norm:.1f}m>{MAX_SHIFT_M}m")
        notes.append("REJET: " + ", ".join(reasons))
    else:
        notes.append(
            f"ACCEPTE: inliers={n_inl} rot={dtheta:+.2f}° "
            f"rmse={rmse_px:.2f}px shift={shift_norm:.2f}m"
        )

    bbox1 = shift_bounds(bbox0, east_m, north_m) if ok else dict(bbox0)

    result = LoFTRResult(
        ok=ok,
        dx_m=float(east_m),
        dy_m=float(north_m),
        dtheta_deg=float(dtheta),
        n_matches=int(match["n_kept"]),
        n_inliers=n_inl,
        ransac_rmse_px=float(rmse_px),
        mean_confidence=mean_conf,
        score=float(score),
        bounds_wgs84=bbox1,
        debug_path=debug_path,
        notes=notes,
    )
    return bbox1, result


def bounds_to_maplibre_coordinates(bounds: dict[str, float]) -> list[list[float]]:
    """Coins MapLibre : TL, TR, BR, BL."""
    w, s, e, n = (
        float(bounds["west"]),
        float(bounds["south"]),
        float(bounds["east"]),
        float(bounds["north"]),
    )
    return [[w, n], [e, n], [e, s], [w, s]]


def refine_enedis_assemble_bbox(
    export_dir: str | Path,
    *,
    debug_dir: str | Path | None = None,
    device: str | None = None,
) -> LoFTRResult:
    """
    Recalage LoFTR du plan Enedis assemble ; met a jour
    `plan_de_synthese_assemble.json` (+ .pgw) si les seuils de securite
    sont respectes. Sinon conserve la BBox V1.

    Point d'entree pipeline (appele depuis main.py apres assemble_dict_plans).
    """
    export_dir = Path(export_dir)
    png = export_dir / "plan_de_synthese_assemble.png"
    js = export_dir / "plan_de_synthese_assemble.json"
    if not png.is_file() or not js.is_file():
        return LoFTRResult(
            ok=False,
            notes=["plan_de_synthese_assemble.{png,json} manquant"],
        )

    meta = json.loads(js.read_text(encoding="utf-8"))
    bbox0 = meta.get("bounds_wgs84")
    if not bbox0:
        return LoFTRResult(ok=False, notes=["bounds_wgs84 manquant dans le JSON"])

    img = _load_image_unicode(png)
    if img is None:
        return LoFTRResult(ok=False, notes=[f"lecture image echouee: {png}"])

    dbg = Path(debug_dir) if debug_dir is not None else export_dir / "loftr_debug"
    bbox1, result = recalibrer_loftr(
        img,
        bbox0,
        debug_dir=dbg,
        device=device,
    )

    meta["bounds_wgs84_v1"] = _normalize_bbox(bbox0)
    meta["loftr"] = result.to_dict()

    if result.ok and result.bounds_wgs84:
        meta["bounds_wgs84"] = dict(result.bounds_wgs84)
        meta["maplibre_coordinates"] = bounds_to_maplibre_coordinates(
            result.bounds_wgs84
        )
        meta["georef_source"] = "loftr_outdoor"
        js.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        try:
            from assemble_dict_plans import write_world_file

            write_world_file(png, meta)
        except Exception as exc:
            result.notes.append(f"pgw: {exc}")
        result.notes.append(f"BBox officielle mise a jour → {js.name}")
    else:
        meta["georef_source"] = "v1_pr_assemble"
        js.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        result.notes.append("BBox V1 conservee (seuils LoFTR non atteints)")

    return result


# ---------------------------------------------------------------------------
# CLI — test Enedis
# ---------------------------------------------------------------------------

def _prepare_enedis(root: Path, out_dir: Path) -> tuple[np.ndarray, dict]:
    """Charge le plan assemble Enedis (cache) ou lance extraction + assemblage."""
    cache = out_dir / "enedis"
    # Reutilise le cache cadastre_matcher si present
    alt = root / ".workdir" / "test_cadastre_match" / "enedis"
    for base in (cache, alt):
        png = base / "plan_de_synthese_assemble.png"
        js = base / "plan_de_synthese_assemble.json"
        if png.is_file() and js.is_file():
            img = _load_image_unicode(png)
            meta = json.loads(js.read_text(encoding="utf-8"))
            if img is not None and meta.get("bounds_wgs84"):
                return img, _normalize_bbox(meta["bounds_wgs84"])

    data = root / "data"
    pdfs = sorted(data.glob("*ENEDIS*.pdf")) + sorted(data.glob("*Enedis*.pdf"))
    if not pdfs:
        raise FileNotFoundError("Aucun PDF Enedis dans data/")
    pdf = pdfs[0]
    cache.mkdir(parents=True, exist_ok=True)

    from assemble_dict_plans import main as assemble_enedis_main
    from parse_enedis import process_pdf

    print(f"  Extraction Enedis : {pdf.name}", flush=True)
    process_pdf(pdf, cache, dpi=300)
    rc = assemble_enedis_main(["-i", str(cache), "-o", str(cache)])
    if rc != 0:
        raise RuntimeError("Assemblage Enedis echoue")
    png = cache / "plan_de_synthese_assemble.png"
    js = cache / "plan_de_synthese_assemble.json"
    img = _load_image_unicode(png)
    meta = json.loads(js.read_text(encoding="utf-8"))
    if img is None:
        raise RuntimeError("PNG Enedis illisible")
    return img, _normalize_bbox(meta["bounds_wgs84"])


def main(argv: list[str] | None = None) -> int:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Deep Matching LoFTR — recalage plan DICT / cadastre IGN"
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        default=None,
        help="PDF (defaut: Enedis dans data/)",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="PNG plan deja extrait",
    )
    parser.add_argument(
        "--bbox",
        type=Path,
        default=None,
        help="JSON bounds_wgs84",
    )
    parser.add_argument(
        "--shift-east",
        type=float,
        default=0.0,
        help="Biais artificiel Est (m) pour tester la recuperation",
    )
    parser.add_argument(
        "--shift-north",
        type=float,
        default=0.0,
        help="Biais artificiel Nord (m)",
    )
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE)
    parser.add_argument("--conf", type=float, default=CONF_MATCH)
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=root / ".workdir" / "ai_matcher",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="cpu | cuda (auto si omis)",
    )
    args = parser.parse_args(argv)

    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("--- ai_matcher (LoFTR outdoor) ---", flush=True)

    if args.image and args.bbox:
        img = _load_image_unicode(args.image.resolve())
        raw = json.loads(args.bbox.read_text(encoding="utf-8"))
        bbox = _normalize_bbox(raw.get("bounds_wgs84") or raw)
        if img is None:
            print("Image illisible", file=sys.stderr)
            return 1
    else:
        try:
            img, bbox = _prepare_enedis(root, out_dir)
        except Exception as exc:
            print(f"Preparation Enedis : {exc}", file=sys.stderr)
            return 1

    print(
        f"  Plan : {img.shape[1]}×{img.shape[0]}  "
        f"BBox W={bbox['west']:.6f} S={bbox['south']:.6f} "
        f"E={bbox['east']:.6f} N={bbox['north']:.6f}",
        flush=True,
    )

    bbox_in = bbox
    if args.shift_east or args.shift_north:
        bbox_in = shift_bounds(bbox, float(args.shift_east), float(args.shift_north))
        print(
            f"  Biais injecte : Est={args.shift_east:+.2f} m  "
            f"Nord={args.shift_north:+.2f} m",
            flush=True,
        )

    print("  LoFTR en cours (1er run = telechargement poids)…", flush=True)
    bbox2, result = recalibrer_loftr(
        img,
        bbox_in,
        size=int(args.size),
        conf_thr=float(args.conf),
        debug_dir=out_dir,
        device=args.device,
    )

    print(
        f"  Matches : {result.n_matches}  inliers RANSAC : {result.n_inliers}  "
        f"RMSE={result.ransac_rmse_px:.2f}px  "
        f"conf moyenne : {result.mean_confidence:.3f}",
        flush=True,
    )
    print(
        f"  Decalage : Est={result.dx_m:+.2f} m  Nord={result.dy_m:+.2f} m  "
        f"rot={result.dtheta_deg:+.3f}°",
        flush=True,
    )
    print(
        f"  Score={result.score * 100:.1f}%  "
        f"{'OK — BBox affinee' if result.ok else 'REJET — BBox V1 conservee'}",
        flush=True,
    )
    for n in result.notes:
        print(f"    · {n}", flush=True)
    if result.debug_path:
        print(f"  Debug matches : {result.debug_path}", flush=True)
    if result.ok and result.bounds_wgs84:
        b = result.bounds_wgs84
        print(
            f"  BBox corrigee : W={b['west']:.6f} S={b['south']:.6f} "
            f"E={b['east']:.6f} N={b['north']:.6f}",
            flush=True,
        )

    (out_dir / "ai_matcher_summary.json").write_text(
        json.dumps(result.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("--- Termine ---", flush=True)
    return 0 if result.ok or result.n_matches > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
