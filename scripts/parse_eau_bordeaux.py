#!/usr/bin/env python3
"""
Extraction du plan A0 Regie Eau Bordeaux Metropole.

- Localise la page plan de detail A0 (page 9 / derniere page), sans le filtre d'emprise
- Lit le tableau PR1/PR2/PR3 en EPSG:3945
- Convertit vers WGS84 (EPSG:4326) via pyproj
- Exporte export/eau_plan.png + export/eau_plan.json

Ne modifie aucun script Enedis.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pymupdf as fitz
from pyproj import Transformer

from extract_dict_metadata import extract_metadata_from_pdf

LABELS = ("PR1", "PR2", "PR3")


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


def page_size_mm(page) -> tuple[float, float]:
    r = page.rect
    return r.width * 25.4 / 72.0, r.height * 25.4 / 72.0


def is_a0_page(page) -> bool:
    w_mm, h_mm = page_size_mm(page)
    # A0 = 841 x 1189 mm (tolérance orientation / rotation)
    sides = sorted((w_mm, h_mm))
    return abs(sides[0] - 841) < 40 and abs(sides[1] - 1189) < 40


def find_detail_page(doc: fitz.Document, forced_page: int | None = None) -> int:
    """
    Retourne l'index 0-based de la page plan de detail A0.
    Cible la page 9 (ou derniere page A0 avec PR), PAS le plan de masse (page 8).
    """
    if forced_page is not None:
        idx = forced_page - 1
        if idx < 0 or idx >= doc.page_count:
            raise ValueError(f"Page {forced_page} hors limites (1..{doc.page_count})")
        return idx

    # 1) Page 9 si elle existe et contient des PR
    if doc.page_count >= 9:
        page9 = doc.load_page(8)
        text9 = page9.get_text("text").lower()
        if "pr1" in text9:
            return 8

    # 2) Derniere page A0 avec PR / plan de detail (index -1 si eligible)
    for i in range(doc.page_count - 1, -1, -1):
        page = doc.load_page(i)
        text = page.get_text("text")
        low = text.lower()
        if "plan de masse" in low:
            continue
        if is_a0_page(page) and "pr1" in low and (
            "plan de detail" in low
            or "plan de détail" in low
            or "3945" in low
        ):
            return i

    # 3) Fallback : derniere page du document
    return doc.page_count - 1


def parse_pr_epsg3945(text: str) -> dict[str, dict[str, float]]:
    """
    Parse le tableau Eau Bordeaux :
        Point / Latitude / Longitude
        PR1  / 1422930.0 / 4186270.0

    Attention : malgre les en-tetes,
      - colonne \"Latitude\"  = X (Easting  EPSG:3945)
      - colonne \"Longitude\" = Y (Northing EPSG:3945)
    Donc : x=premier nombre, y=second nombre (pas d'inversion).
    """
    prs: dict[str, dict[str, float]] = {}

    # Bloc multi-lignes : PR1\n1422930.0\n4186270.0
    pattern_block = re.compile(
        r"(PR[123])\s*[\r\n]+\s*(-?\d+(?:\.\d+)?)\s*[\r\n]+\s*(-?\d+(?:\.\d+)?)",
        re.IGNORECASE,
    )
    for label, a, b in pattern_block.findall(text):
        # Latitude col -> X, Longitude col -> Y
        x, y = float(a), float(b)
        prs[label.upper()] = {"x": x, "y": y, "epsg": 3945}

    if len(prs) == 3:
        return prs

    pattern_line = re.compile(
        r"(PR[123])\s*[:=]?\s*(-?\d+(?:\.\d+)?)\s*[;,\s]+(-?\d+(?:\.\d+)?)",
        re.IGNORECASE,
    )
    for label, a, b in pattern_line.findall(text):
        x, y = float(a), float(b)
        prs[label.upper()] = {"x": x, "y": y, "epsg": 3945}

    if not all(k in prs for k in LABELS):
        raise RuntimeError(
            "Tableau PR1/PR2/PR3 (EPSG:3945) introuvable ou incomplet dans le texte PDF."
        )
    return prs


def convert_pr_to_wgs84(
    prs_3945: dict[str, dict[str, float]],
) -> dict[str, dict[str, float]]:
    """
    Conversion stricte EPSG:3945 -> WGS84.
    always_xy=True : transform(easting_X, northing_Y) -> (lon, lat)
    Exemple : transform(1422930.0, 4186270.0)
    """
    transformer = Transformer.from_crs("EPSG:3945", "EPSG:4326", always_xy=True)
    out: dict[str, dict[str, float]] = {}
    for label in LABELS:
        x = float(prs_3945[label]["x"])
        y = float(prs_3945[label]["y"])
        lon, lat = transformer.transform(x, y)
        out[label] = {
            "longitude": float(lon),
            "latitude": float(lat),
            "epsg": 4326,
        }
    return out


def page_point_to_image_px(
    page: fitz.Page, x: float, y: float, dpi: float
) -> tuple[float, float]:
    """Point page PDF -> pixel image (meme convention que get_pixmap(Matrix(dpi/72)))."""
    zoom = dpi / 72.0
    p = fitz.Point(x, y) * page.rotation_matrix
    return float(p.x * zoom), float(p.y * zoom)


def map_raster_bbox_px(page: fitz.Page, dpi: float) -> tuple[float, float, float, float]:
    """BBox pixels de la plus grande image raster (fond de plan)."""
    infos = page.get_image_info(xrefs=True)
    if not infos:
        r = page.rect
        x0, y0 = page_point_to_image_px(page, r.x0, r.y0, dpi)
        x1, y1 = page_point_to_image_px(page, r.x1, r.y1, dpi)
        return min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0)

    big = max(infos, key=lambda i: int(i.get("width", 0)) * int(i.get("height", 0)))
    bbox = fitz.Rect(big["bbox"])
    corners = [
        page_point_to_image_px(page, bbox.x0, bbox.y0, dpi),
        page_point_to_image_px(page, bbox.x1, bbox.y0, dpi),
        page_point_to_image_px(page, bbox.x1, bbox.y1, dpi),
        page_point_to_image_px(page, bbox.x0, bbox.y1, dpi),
    ]
    xs = [c[0] for c in corners]
    ys = [c[1] for c in corners]
    return min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)


def parse_scale_denominator(text: str) -> float:
    m = re.search(r"Echelle\s*:\s*1\s*[:/]\s*(\d+(?:[.,]\d+)?)", text, re.IGNORECASE)
    if m:
        return float(m.group(1).replace(",", "."))
    m = re.search(r"1\s*[:/]\s*(\d+(?:[.,]\d+)?)", text)
    if m:
        return float(m.group(1).replace(",", "."))
    return 500.0


def meters_per_pixel_paper(scale_denom: float, dpi: float) -> float:
    return (scale_denom / 1000.0) * (25.4 / dpi)


def extract_pr_label_pixels(
    page: fitz.Page, dpi: float
) -> dict[str, dict[str, float]]:
    """Positions pixels des libelles texte PR1/PR2/PR3 (PyMuPDF search_for)."""
    out: dict[str, dict[str, float]] = {}
    for label in LABELS:
        hits = page.search_for(label)
        if not hits:
            # Variantes
            hits = page.search_for(label.replace("PR", "PR "))
        if not hits:
            continue
        # Preferer le hit le plus au centre de la carte si plusieurs, sinon le premier
        best = min(
            hits,
            key=lambda r: abs(((r.x0 + r.x1) / 2) - page.rect.width / 2)
            + abs(((r.y0 + r.y1) / 2) - page.rect.height / 2),
        )
        cx = (best.x0 + best.x1) / 2.0
        cy = (best.y0 + best.y1) / 2.0
        px, py = page_point_to_image_px(page, cx, cy, dpi)
        out[label] = {"x": px, "y": py, "page_pt": [cx, cy]}
    return out


def refine_marker_near(
    img_bgr: np.ndarray, x: float, y: float, search_r: int = 80
) -> tuple[float, float]:
    """Affine un centre de marqueur sombre (croix/cercle) autour d'une position estimee."""
    h, w = img_bgr.shape[:2]
    cx, cy = int(round(x)), int(round(y))
    x0, y0 = max(0, cx - search_r), max(0, cy - search_r)
    x1, y1 = min(w, cx + search_r + 1), min(h, cy + search_r + 1)
    roi = img_bgr[y0:y1, x0:x1]
    if roi.size < 20:
        return float(x), float(y)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    dark = (gray < 50).astype(np.uint8) * 255
    dark = cv2.morphologyEx(
        dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )
    n, _lab, stats, cents = cv2.connectedComponentsWithStats(dark)
    best = None
    best_d = float("inf")
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        bw = stats[i, cv2.CC_STAT_WIDTH]
        bh = stats[i, cv2.CC_STAT_HEIGHT]
        if area < 5 or area > 400:
            continue
        if bw > 40 or bh > 40:
            continue
        px = float(cents[i][0] + x0)
        py = float(cents[i][1] + y0)
        d = (px - x) ** 2 + (py - y) ** 2
        if d < best_d:
            best_d = d
            best = (px, py)
    return best if best is not None else (float(x), float(y))


def compute_pr_pixels_on_map(
    page: fitz.Page,
    img_bgr: np.ndarray,
    prs_3945: dict[str, dict[str, float]],
    text: str,
    dpi: float,
) -> tuple[dict[str, dict[str, float]], dict]:
    """
    Position pixel exacte des 3 PR sur le plan.

    1) Cherche les libelles PR1/PR2/PR3 via PyMuPDF.
    2) Si les hits sont uniquement dans le cartouche (bas de page), calcule
       les positions carte via EPSG:3945 + echelle papier (1:N) sur le raster,
       puis affine localement sur un marqueur sombre voisin.
    """
    label_px = extract_pr_label_pixels(page, dpi)
    h, w = img_bgr.shape[:2]
    scale_den = parse_scale_denominator(text)
    mpp = meters_per_pixel_paper(scale_den, dpi)
    mx, my, mw, mh = map_raster_bbox_px(page, dpi)

    # Hits \"cartouche\" si tous dans le quart bas de l'image et proches
    table_only = False
    if len(label_px) == 3:
        ys = [label_px[k]["y"] for k in LABELS]
        xs = [label_px[k]["x"] for k in LABELS]
        table_only = (
            min(ys) > h * 0.75
            and (max(ys) - min(ys)) < h * 0.08
            and (max(xs) - min(xs)) < w * 0.08
        )

    info = {
        "scale_denominator": scale_den,
        "dpi": dpi,
        "meters_per_pixel_paper": mpp,
        "map_bbox_px": {"x": mx, "y": my, "w": mw, "h": mh},
        "label_pixels": label_px,
        "table_labels_only": table_only,
    }

    if len(label_px) == 3 and not table_only:
        # Libelles sur la carte : affiner autour du texte
        pr_pixels = {}
        for k in LABELS:
            px, py = refine_marker_near(img_bgr, label_px[k]["x"], label_px[k]["y"])
            pr_pixels[k] = {"x": px, "y": py}
        info["method"] = "pymupdf_text_refined"
        return pr_pixels, info

    # Calcul carte : distances EPSG:3945 -> pixels via echelle papier, nord en haut
    xs = [float(prs_3945[k]["x"]) for k in LABELS]
    ys = [float(prs_3945[k]["y"]) for k in LABELS]
    geo_cx, geo_cy = sum(xs) / 3.0, sum(ys) / 3.0
    map_cx, map_cy = mx + mw / 2.0, my + mh / 2.0

    pr_pixels = {}
    for k in LABELS:
        X, Y = float(prs_3945[k]["x"]), float(prs_3945[k]["y"])
        px = map_cx + (X - geo_cx) / mpp
        py = map_cy - (Y - geo_cy) / mpp
        px, py = refine_marker_near(img_bgr, px, py, search_r=100)
        pr_pixels[k] = {"x": float(px), "y": float(py)}
    info["method"] = "epsg3945_scale_on_map_raster_refined"
    return pr_pixels, info


def render_page_png(page, dpi: int = 150) -> np.ndarray:
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    return pixmap_to_bgr(pix)


def process_pdf(
    pdf_path: Path,
    out_dir: Path,
    dpi: int = 150,
    page_num: int | None = None,
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(pdf_path)
    try:
        page_index = find_detail_page(doc, forced_page=page_num)
        page = doc.load_page(page_index)
        text = page.get_text("text")

        print(f"  Page selectionnee : {page_index + 1}/{doc.page_count}", flush=True)
        print(
            f"  Taille : {page.rect.width:.0f}x{page.rect.height:.0f} pt "
            f"(rotation={page.rotation})",
            flush=True,
        )

        prs_3945 = parse_pr_epsg3945(text)
        print(
            "  PR EPSG:3945 (X=Latitude col, Y=Longitude col) :",
            {k: (v["x"], v["y"]) for k, v in prs_3945.items()},
            flush=True,
        )

        # Detection CRS cartouche + validation X/Y
        crs_detection = None
        src_epsg = 3945
        try:
            from detect_crs import (
                detect_crs_from_text,
                refine_crs_with_samples,
                to_wgs84 as crs_to_wgs84,
                validate_xy_pair,
            )

            crs_detection = detect_crs_from_text(text)
            samples = [(float(v["x"]), float(v["y"])) for v in prs_3945.values()]
            crs_detection = refine_crs_with_samples(crs_detection, samples)
            if crs_detection.confidence >= 0.5:
                if 3942 <= crs_detection.epsg <= 3950 or crs_detection.epsg == 2154:
                    src_epsg = crs_detection.epsg
            fixed: dict[str, dict[str, float]] = {}
            for k, v in prs_3945.items():
                xx, yy, swapped, _sc = validate_xy_pair(
                    float(v["x"]), float(v["y"]), src_epsg
                )
                fixed[k] = {"x": xx, "y": yy, "epsg": src_epsg}
                if swapped:
                    print(f"  [warn] {k}: inversion X/Y corrigee", flush=True)
            prs_3945 = fixed
            print(
                f"  CRS detecte : EPSG:{crs_detection.epsg} "
                f"({crs_detection.name}, conf={crs_detection.confidence:.2f}) "
                f"-> utilise EPSG:{src_epsg}",
                flush=True,
            )

            if src_epsg != 3945:
                prs_4326 = {
                    k: {
                        "longitude": crs_to_wgs84(v["x"], v["y"], src_epsg)[0],
                        "latitude": crs_to_wgs84(v["x"], v["y"], src_epsg)[1],
                    }
                    for k, v in prs_3945.items()
                }
            else:
                prs_4326 = convert_pr_to_wgs84(prs_3945)
        except Exception as exc:
            print(f"  [warn] detect_crs indisponible : {exc}", flush=True)
            prs_4326 = convert_pr_to_wgs84(prs_3945)
        print(
            "  PR WGS84 :",
            {
                k: (round(v["longitude"], 6), round(v["latitude"], 6))
                for k, v in prs_4326.items()
            },
            flush=True,
        )

        print(f"  Rendu PNG @ {dpi} DPI...", flush=True)
        img = render_page_png(page, dpi=dpi)

        clean_info = None
        try:
            from clean_overlays import clean_overlay

            img, clean_info = clean_overlay(
                img,
                operator="eau",
                debug_dir=out_dir,
                fill_rgb_white=True,
            )
            # Eau : conserve BGR opaque pour la detection PR / assemble
            if img.ndim == 3 and img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            print(
                f"  Clean overlays : {clean_info.pixels_masked} px masques "
                f"({len(clean_info.boxes)} zones)",
                flush=True,
            )
        except Exception as exc:
            print(f"  [warn] clean_overlays : {exc}", flush=True)

        png_path = out_dir / "eau_plan.png"
        if not imwrite_unicode(png_path, img):
            raise RuntimeError(f"Echec ecriture {png_path}")

        pr_pixels, pix_info = compute_pr_pixels_on_map(
            page, img, prs_3945, text, float(dpi)
        )
        print(
            f"  PR pixels [{pix_info.get('method')}] :",
            {k: (round(v["x"], 1), round(v["y"], 1)) for k, v in pr_pixels.items()},
            flush=True,
        )

        # GCP PR -> affine pixel/CRS (calage centimetrique)
        georef_block: dict = {
            "georef_method": "pr_table_cartouche",
            "georef_ok": False,
        }
        try:
            from georef_vision import (
                Gcp,
                affine_scale_rotation,
                corners_wgs84_from_affine,
                fit_affine_ransac,
                georeference_image,
            )

            # 1) Vision carroyage (souvent absente sur A0 Eau)
            vision = georeference_image(img, src_epsg, min_gcps=3, prefer_margins=True)
            if vision.ok:
                georef_block = vision.to_meta()
                print(
                    f"  Georef vision OK rms={vision.rms_m:.3f} m",
                    flush=True,
                )
            else:
                # 2) Fallback GCP = PR detectes
                gcps = []
                for k in LABELS:
                    if k not in pr_pixels or k not in prs_3945:
                        continue
                    gcps.append(
                        Gcp(
                            u=float(pr_pixels[k]["x"]),
                            v=float(pr_pixels[k]["y"]),
                            x=float(prs_3945[k]["x"]),
                            y=float(prs_3945[k]["y"]),
                            score=1.0,
                            source="pr_table",
                            label=k,
                        )
                    )
                M, mask, rms = fit_affine_ransac(gcps, ransac_thresh_m=5.0)
                if M is not None and sum(mask) >= 3:
                    h, w = img.shape[:2]
                    geo = corners_wgs84_from_affine(M, w, h, src_epsg)
                    mpp_x, mpp_y, rot = affine_scale_rotation(M)
                    georef_block = {
                        "georef_method": "pr_gcp_affine_ransac",
                        "georef_ok": True,
                        "georef_fallback": False,
                        "crs_source": f"EPSG:{src_epsg}",
                        "gcps": [g.to_dict() for g in gcps],
                        "affine_pixel_to_crs": M.tolist(),
                        "affine_inliers": mask,
                        "georef_rms_m": rms,
                        "meters_per_pixel": float(0.5 * (mpp_x + mpp_y)),
                        "georef_rotation_deg": rot,
                        **geo,
                    }
                    print(
                        f"  Georef PR-GCP OK rms={rms:.3f} m  mpp={georef_block['meters_per_pixel']:.5f}",
                        flush=True,
                    )
                else:
                    georef_block["georef_notes"] = [
                        "vision insuffisante",
                        f"PR-GCP inliers={sum(mask) if mask else 0}",
                    ]
                    print("  Georef : calage PR sans affine stable (assemblage via PR)", flush=True)
        except Exception as exc:
            print(f"  [warn] georef_vision : {exc}", flush=True)

        meta = {
            "source": pdf_path.name,
            "source_path": str(pdf_path.resolve()),
            "operator": "REGIE-EAU-BORDEAUX-METROPOLE",
            "page_source": page_index + 1,
            "page_label": "plan_detail_A0",
            "dpi": dpi,
            "page_rotation": page.rotation,
            "page_size_pt": {"width": page.rect.width, "height": page.rect.height},
            "image_size_px": {"width": int(img.shape[1]), "height": int(img.shape[0])},
            "crs_source": f"EPSG:{src_epsg}",
            "crs_output": "EPSG:4326",
            "crs_detection": crs_detection.to_dict() if crs_detection else None,
            "column_mapping": {
                "Latitude": "X_easting_epsg3945",
                "Longitude": "Y_northing_epsg3945",
            },
            "points_reference_epsg3945": {
                k: {"x": v["x"], "y": v["y"]} for k, v in prs_3945.items()
            },
            "points_reference": {
                k: {"longitude": v["longitude"], "latitude": v["latitude"]}
                for k, v in prs_4326.items()
            },
            "pr_pixels": pr_pixels,
            "pr_pixels_info": pix_info,
            "image": png_path.name,
            "clean_overlays": clean_info.to_dict() if clean_info else None,
            **{k: v for k, v in georef_block.items() if v is not None},
        }
        m = re.search(r"Echelle\s*:\s*([^\n\r]+)", text, re.IGNORECASE)
        if m:
            meta["scale_label"] = m.group(1).strip()

        try:
            meta["metadata"] = extract_metadata_from_pdf(
                str(pdf_path), operator="eau_bordeaux"
            )
            print(
                f"  Metadata DICT : urgence={meta['metadata'].get('urgence_tel')}  "
                f"classe={meta['metadata'].get('classe_precision')}  "
                f"ref={meta['metadata'].get('reference')}",
                flush=True,
            )
        except Exception as exc:
            print(f"  [warn] metadata Eau : {exc}", flush=True)
            meta["metadata"] = None

        json_path = out_dir / "eau_plan.json"
        json_path.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return png_path, json_path
    finally:
        doc.close()


def main(argv=None) -> int:
    default_pdf = (
        Path(__file__).resolve().parent.parent
        / "2026011000029D_Reponse_REGIE-EAU-BORDEAUX-METROPOLE_467816235.pdf"
    )
    parser = argparse.ArgumentParser(
        description="Extrait le plan A0 Eau Bordeaux + PR EPSG:3945 -> WGS84."
    )
    parser.add_argument(
        "pdf",
        nargs="?",
        type=Path,
        default=None,
        help="Chemin du PDF Regie Eau Bordeaux Metropole",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "export",
    )
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument(
        "--page",
        type=int,
        default=None,
        help="Numero de page 1-based force (sinon auto : page 9 / plan de detail A0)",
    )
    args = parser.parse_args(argv)

    pdf_path = args.pdf
    if pdf_path is None:
        # Cherche le PDF nominal a cote du repo / Desktop
        candidates = [
            default_pdf,
            Path(
                r"C:\Users\Maël\Desktop\DICT_Plan\Test\DICT BOULIAC"
                r"\2026011000029D_Reponse_REGIE-EAU-BORDEAUX-METROPOLE_467816235.pdf"
            ),
        ]
        pdf_path = next((p for p in candidates if p.is_file()), None)
        if pdf_path is None:
            print(
                "PDF introuvable. Passez le chemin en argument.\n"
                "Exemple : py parse_eau_bordeaux.py "
                "\"...\\2026011000029D_Reponse_REGIE-EAU-BORDEAUX-METROPOLE_467816235.pdf\"",
                file=sys.stderr,
            )
            return 1

    pdf_path = pdf_path.resolve()
    if not pdf_path.is_file():
        print(f"Fichier introuvable : {pdf_path}", file=sys.stderr)
        return 1

    out_dir = args.output.resolve()
    print(f"--- Extraction Eau Bordeaux : {pdf_path.name} ---", flush=True)
    try:
        png_path, json_path = process_pdf(
            pdf_path, out_dir, dpi=args.dpi, page_num=args.page
        )
    except Exception as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 1

    print(f"\n  PNG  : {png_path}", flush=True)
    print(f"  JSON : {json_path}", flush=True)
    print("--- Termine ---", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
