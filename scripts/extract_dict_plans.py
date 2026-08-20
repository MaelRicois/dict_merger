#!/usr/bin/env python3
"""
Extraction des plans DICT / Enedis (version stable).

- Detecte les pages de plan de detail
- Rogne le cadre cartographique (OpenCV)
- Extrait PR1/PR2/PR3 WGS84 depuis le texte PDF (si presents)
- Exporte PNG 300 DPI + JSON (sans estimation artificielle)
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pymupdf as fitz


def imwrite_unicode(path: str | Path, image: np.ndarray) -> bool:
    path = Path(path)
    ext = path.suffix if path.suffix else ".png"
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        return False
    buf.tofile(str(path))
    return True


def extraire_coordonnees_pr(texte: str) -> dict:
    coords = {}
    pattern = r"(PR[1-3])\s*:\s*(-?\d+\.\d+)\s*;\s*(-?\d+\.\d+)"
    for point_id, lon, lat in re.findall(pattern, texte):
        coords[point_id] = {
            "longitude": float(lon),
            "latitude": float(lat),
        }
    return coords


def est_page_plan_detail(texte: str) -> bool:
    t = texte.lower()
    t_norm = (
        t.replace("é", "e")
        .replace("è", "e")
        .replace("ê", "e")
        .replace("°", "")
        .replace("º", "")
    )
    return (
        "plan de detail" in t_norm
        or "carte n" in t_norm
        or "pr1:" in t_norm
        or "pr1 :" in t_norm
    )


def pixmap_to_bgr(pixmap) -> np.ndarray:
    img = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
        pixmap.height, pixmap.width, pixmap.n
    )
    if pixmap.n == 4:
        return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    if pixmap.n == 1:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def _pics_projection(profil, seuil_ratio=0.35, min_distance=30):
    if profil.size == 0:
        return []
    seuil = float(np.max(profil)) * seuil_ratio
    if seuil <= 0:
        return []
    pics = []
    for i in range(1, len(profil) - 1):
        if profil[i] >= seuil and profil[i] >= profil[i - 1] and profil[i] >= profil[i + 1]:
            if pics and i - pics[-1] < min_distance:
                if profil[i] > profil[pics[-1]]:
                    pics[-1] = i
            else:
                pics.append(i)
    return pics


def detecter_cadre_par_lignes(gray):
    page_h, page_w = gray.shape[:2]
    _, binary = cv2.threshold(gray, 90, 255, cv2.THRESH_BINARY_INV)

    vert_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (1, max(25, page_h // 25))
    )
    vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vert_kernel)
    col_sum = np.sum(vertical > 0, axis=0).astype(np.float64)

    horz_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (max(25, page_w // 25), 1)
    )
    horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horz_kernel)
    row_sum = np.sum(horizontal > 0, axis=1).astype(np.float64)

    col_sum = cv2.GaussianBlur(col_sum.reshape(1, -1), (1, 31), 0).ravel()
    row_sum = cv2.GaussianBlur(row_sum.reshape(-1, 1), (31, 1), 0).ravel()

    v_pics = _pics_projection(
        col_sum, seuil_ratio=0.30, min_distance=max(20, page_w // 80)
    )
    h_pics = _pics_projection(
        row_sum, seuil_ratio=0.30, min_distance=max(20, page_h // 80)
    )

    left_candidates = [p for p in v_pics if 0.10 * page_w <= p <= 0.32 * page_w]
    right_candidates = [p for p in v_pics if 0.85 * page_w <= p <= 0.995 * page_w]
    top_candidates = [p for p in h_pics if 0.03 * page_h <= p <= 0.22 * page_h]
    bottom_candidates = [p for p in h_pics if 0.78 * page_h <= p <= 0.98 * page_h]

    if not (
        left_candidates and right_candidates and top_candidates and bottom_candidates
    ):
        return None

    best = None
    best_area = 0
    for x0 in left_candidates:
        for x1 in right_candidates:
            if x1 - x0 < 0.45 * page_w:
                continue
            for y0 in top_candidates:
                for y1 in bottom_candidates:
                    if y1 - y0 < 0.50 * page_h:
                        continue
                    area = (x1 - x0) * (y1 - y0)
                    if area > best_area:
                        best_area = area
                        best = (int(x0), int(y0), int(x1 - x0), int(y1 - y0))

    if best is None or best_area < 0.28 * page_w * page_h:
        return None
    return best


def detecter_cadre_carte(image_bgr):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    cadre = detecter_cadre_par_lignes(gray)
    if cadre is None:
        return None
    x, y, w, h = cadre
    inset = 2
    return x + inset, y + inset, max(1, w - 2 * inset), max(1, h - 2 * inset)


def rogner_sur_cadre(image_bgr):
    cadre = detecter_cadre_carte(image_bgr)
    if cadre is None:
        h, w = image_bgr.shape[:2]
        return image_bgr, {"x": 0, "y": 0, "w": w, "h": h}, False

    x, y, w, h = cadre
    h_img, w_img = image_bgr.shape[:2]
    x0, y0 = max(0, int(x)), max(0, int(y))
    x1, y1 = min(w_img, int(x + w)), min(h_img, int(y + h))
    if x1 <= x0 or y1 <= y0:
        return image_bgr, {"x": 0, "y": 0, "w": w_img, "h": h_img}, False

    cropped = image_bgr[y0:y1, x0:x1].copy()
    return cropped, {"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0}, True


def refine_circle_center(
    gray: np.ndarray, x: float, y: float, search_r: int = 45
) -> tuple[float, float]:
    h, w = gray.shape
    cx, cy = int(round(x)), int(round(y))
    x0, y0 = max(0, cx - search_r), max(0, cy - search_r)
    x1, y1 = min(w, cx + search_r + 1), min(h, cy + search_r + 1)
    roi = gray[y0:y1, x0:x1]
    if roi.size < 20:
        return float(x), float(y)
    blur = cv2.GaussianBlur(roi, (5, 5), 0)
    circles = cv2.HoughCircles(
        blur,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=8,
        param1=100,
        param2=16,
        minRadius=5,
        maxRadius=max(8, search_r // 2),
    )
    if circles is None:
        return float(x), float(y)
    best, best_d = (float(x), float(y)), 1e9
    for c in circles[0]:
        px, py = float(c[0]) + x0, float(c[1]) + y0
        d = (px - x) ** 2 + (py - y) ** 2
        if d < best_d:
            best_d, best = d, (px, py)
    return best


def detecter_pr_pixels_page_a3(
    page: fitz.Page,
    image_full_bgr: np.ndarray,
    dpi: int,
    map_x_min: float | None = None,
) -> dict[str, dict[str, float]]:
    """
    Positions PR en pixels sur la page PDF rendue (A3 fixe), AVANT rognage.
    Les recherches de cercles sont contraintes a la zone carte (droite de la legende).
    """
    gray = cv2.cvtColor(image_full_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    zoom = dpi / 72.0
    # Zone carte : a droite de la legende (~13-22% de largeur)
    x_min = float(map_x_min) if map_x_min is not None else w * 0.12
    pr_full: dict[str, dict[str, float]] = {}

    for label in ("PR1", "PR2", "PR3"):
        hits = page.search_for(label)
        pts = []
        for rect in hits:
            center = fitz.Point((rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2)
            mapped = center * page.rotation_matrix
            fx, fy = mapped.x * zoom, mapped.y * zoom
            if not (0 <= fx < w and 0 <= fy < h):
                continue
            if fy < h * 0.08:
                continue
            # Si le label est dans la legende, decale la recherche vers la carte
            if fx < x_min:
                fx = x_min + 40
            pts.append((fx, fy))
        if not pts:
            continue
        # Prefere le hit le plus a droite (sur la carte, pas la legende)
        pts.sort(key=lambda p: p[0], reverse=True)
        mx, my = pts[0]
        if len(pts) > 1:
            # Moyenne des hits dans la zone carte
            in_map = [p for p in pts if p[0] >= x_min]
            if in_map:
                mx = float(np.mean([p[0] for p in in_map]))
                my = float(np.mean([p[1] for p in in_map]))
        rx, ry = refine_circle_center(gray, mx, my, search_r=55)
        # Si le raffinement retombe hors carte, garde le point texte
        if rx < x_min:
            rx, ry = mx, my
        pr_full[label] = {"x": float(rx), "y": float(ry)}
    return pr_full


def traiter_pdf_dict(pdf_path, output_dir="../export", dpi=300):
    if not os.path.exists(pdf_path):
        print(f"Erreur : Le fichier '{pdf_path}' n'existe pas.")
        return

    os.makedirs(output_dir, exist_ok=True)
    doc = fitz.open(pdf_path)
    print(
        f"--- Debut du traitement : {os.path.basename(pdf_path)} ({len(doc)} pages) ---",
        flush=True,
    )

    pages_traitees = 0
    for index_page in range(len(doc)):
        page = doc[index_page]
        num_page = index_page + 1
        texte = page.get_text() or ""
        if not est_page_plan_detail(texte):
            continue

        pages_traitees += 1
        print(f"\n[+] Plan detecte a la Page {num_page}", flush=True)

        points_gps = extraire_coordonnees_pr(texte)
        if points_gps and all(k in points_gps for k in ("PR1", "PR2", "PR3")):
            print(f"    PR GPS : {points_gps}", flush=True)
        else:
            print(
                "    Aucun trio PR1/PR2/PR3 dans le texte "
                "(page exportee mais ignoree a l'assemblage)",
                flush=True,
            )
            points_gps = points_gps or {}

        crs_detection = None
        try:
            from detect_crs import detect_crs_from_text

            crs_detection = detect_crs_from_text(texte)
            print(
                f"    CRS : EPSG:{crs_detection.epsg} "
                f"({crs_detection.method}, conf={crs_detection.confidence:.2f})",
                flush=True,
            )
        except Exception as exc:
            print(f"    [warn] detect_crs : {exc}", flush=True)

        zoom = dpi / 72.0
        pixmap = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        image_bgr = pixmap_to_bgr(pixmap)
        page_h, page_w = image_bgr.shape[:2]

        # Cadre d'abord pour contraindre les PR a la zone carte
        image_out, crop_info, cadre_ok = rogner_sur_cadre(image_bgr)

        pr_full = {}
        if all(k in points_gps for k in ("PR1", "PR2", "PR3")):
            pr_full = detecter_pr_pixels_page_a3(
                page, image_bgr, dpi, map_x_min=float(crop_info["x"])
            )
            if pr_full:
                print(f"    PR pixels page A3 : {pr_full}", flush=True)

        if cadre_ok:
            print(
                f"    Cadre : x={crop_info['x']}, y={crop_info['y']}, "
                f"w={crop_info['w']}, h={crop_info['h']}",
                flush=True,
            )
        else:
            print("    Aucun cadre fiable — page entiere conservee", flush=True)

        # Derive aussi les coords dans l'image rognee (pour debug)
        pr_crop = {}
        for k, v in pr_full.items():
            pr_crop[k] = {
                "x": float(v["x"] - crop_info["x"]),
                "y": float(v["y"] - crop_info["y"]),
            }

        # GCP vision optionnel (mires) + calage PR WGS84 si dispo
        georef_block: dict = {}
        try:
            from georef_vision import (
                Gcp,
                fit_affine_ransac,
                georeference_image,
                lonlat_to_mercator,
                corners_wgs84_from_affine,
                affine_scale_rotation,
            )

            # Pour Enedis les PR sont en lon/lat → calage en mercator 3857
            vision = georeference_image(
                image_out, 3857, min_gcps=4, prefer_margins=True
            )
            if vision.ok:
                georef_block = vision.to_meta()
                print(
                    f"    Georef vision OK rms={vision.rms_m:.3f} m",
                    flush=True,
                )
            elif len(pr_crop) >= 3 and all(k in points_gps for k in ("PR1", "PR2", "PR3")):
                gcps = []
                for k in ("PR1", "PR2", "PR3"):
                    mx, my = lonlat_to_mercator(
                        points_gps[k]["longitude"], points_gps[k]["latitude"]
                    )
                    gcps.append(
                        Gcp(
                            u=pr_crop[k]["x"],
                            v=pr_crop[k]["y"],
                            x=mx,
                            y=my,
                            score=1.0,
                            source="pr_wgs84",
                            label=k,
                        )
                    )
                M, mask, rms = fit_affine_ransac(gcps, ransac_thresh_m=3.0)
                if M is not None:
                    h, w = image_out.shape[:2]
                    geo = corners_wgs84_from_affine(M, w, h, 3857)
                    mpp_x, mpp_y, rot = affine_scale_rotation(M)
                    georef_block = {
                        "georef_method": "pr_wgs84_affine_ransac",
                        "georef_ok": True,
                        "crs_source": "EPSG:3857",
                        "gcps": [g.to_dict() for g in gcps],
                        "affine_pixel_to_crs": M.tolist(),
                        "affine_inliers": mask,
                        "georef_rms_m": rms,
                        "meters_per_pixel": float(0.5 * (mpp_x + mpp_y)),
                        "georef_rotation_deg": rot,
                        **geo,
                    }
                    print(
                        f"    Georef PR-GCP OK rms={rms:.3f} m",
                        flush=True,
                    )
        except Exception as exc:
            print(f"    [warn] georef_vision : {exc}", flush=True)

        base_name = f"plan_page_{num_page}"
        img_path = os.path.join(output_dir, f"{base_name}.png")
        json_path = os.path.join(output_dir, f"{base_name}.json")

        clean_info = None
        try:
            from clean_overlays import clean_overlay

            # Debug une seule fois (premiere dalle) pour ne pas ecraser a chaque page
            write_debug = pages_traitees == 1
            image_out, clean_info = clean_overlay(
                image_out,
                operator="enedis",
                debug_dir=output_dir if write_debug else None,
                fill_rgb_white=True,
            )
            # Assemblage Enedis attend souvent BGR opaque : aplats blancs deja peints,
            # on recompose BGR pour compatibilite (alpha ignoree ensuite)
            if image_out.ndim == 3 and image_out.shape[2] == 4:
                # Zones alpha 0 deja blanches ; drop alpha -> BGR
                image_out = cv2.cvtColor(image_out, cv2.COLOR_BGRA2BGR)
            print(
                f"    Clean overlays : {clean_info.pixels_masked} px "
                f"({len(clean_info.boxes)} zones)",
                flush=True,
            )
        except Exception as exc:
            print(f"    [warn] clean_overlays : {exc}", flush=True)

        imwrite_unicode(img_path, image_out)

        meta = {
            "page_source": num_page,
            "points_reference": points_gps,
            "pr_pixels_full_page": pr_full,
            "pr_pixels_cropped": pr_crop,
            "fichier_source": os.path.basename(pdf_path),
            "dpi": dpi,
            "page_size_px": {"width": int(page_w), "height": int(page_h)},
            "cadre_detecte": cadre_ok,
            "crop_px": crop_info,
            "image_size_px": {
                "width": int(image_out.shape[1]),
                "height": int(image_out.shape[0]),
            },
            "crs_source": (
                f"EPSG:{crs_detection.epsg}"
                if crs_detection
                else "EPSG:4326"
            ),
            "crs_detection": crs_detection.to_dict() if crs_detection else None,
            "clean_overlays": clean_info.to_dict() if clean_info else None,
            **georef_block,
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=4)

        print(
            f"    Image : {img_path} ({image_out.shape[1]}x{image_out.shape[0]})",
            flush=True,
        )

    doc.close()
    print(
        f"\n--- Traitement termine : {pages_traitees} plan(s) dans '{output_dir}' ---",
        flush=True,
    )


if __name__ == "__main__":
    fichier_pdf = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "../2026011000029D_Reponse_ENEDIS-DRAQN-GEX-Gironde_467820579.pdf"
    )
    out = sys.argv[2] if len(sys.argv) > 2 else "../export"
    traiter_pdf_dict(fichier_pdf, output_dir=out)
