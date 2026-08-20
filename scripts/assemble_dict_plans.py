#!/usr/bin/env python3
"""
Assemblage georeference des dalles DICT (version stable).

Regle stricte :
- Assemble UNIQUEMENT les dalles possedant PR1, PR2 et PR3 valides dans le JSON.
- Aucune estimation / emprise artificielle (ex: page 9 sans PR → ignoree).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from itertools import permutations
from pathlib import Path

import cv2
import numpy as np

EARTH_RADIUS = 6378137.0
MAX_LAT = 85.05112878


def lonlat_to_mercator(lon: float, lat: float) -> tuple[float, float]:
    lat = max(min(lat, MAX_LAT), -MAX_LAT)
    x = math.radians(lon) * EARTH_RADIUS
    y = math.log(math.tan(math.pi / 4 + math.radians(lat) / 2)) * EARTH_RADIUS
    return x, y


def mercator_to_lonlat(x: float, y: float) -> tuple[float, float]:
    lon = math.degrees(x / EARTH_RADIUS)
    lat = math.degrees(2 * math.atan(math.exp(y / EARTH_RADIUS)) - math.pi / 2)
    return lon, lat


def haversine_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def imread_unicode(path: Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def imwrite_unicode(path: Path, image: np.ndarray) -> bool:
    ext = path.suffix if path.suffix else ".png"
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        return False
    buf.tofile(str(path))
    return True


def has_valid_prs(prs: dict) -> bool:
    if not all(k in prs for k in ("PR1", "PR2", "PR3")):
        return False
    try:
        for k in ("PR1", "PR2", "PR3"):
            lon = float(prs[k]["longitude"])
            lat = float(prs[k]["latitude"])
            if not (-180 <= lon <= 180 and -90 <= lat <= 90):
                return False
    except (KeyError, TypeError, ValueError):
        return False
    return True


def load_tiles(export_dir: Path) -> list[dict]:
    """Charge uniquement les dalles avec PR1/PR2/PR3 valides."""
    tiles = []
    for json_path in sorted(export_dir.glob("plan_page_*.json")):
        with open(json_path, encoding="utf-8") as f:
            meta = json.load(f)

        prs = meta.get("points_reference") or {}
        if not has_valid_prs(prs):
            print(f"  Ignore {json_path.name} : pas de trio PR1/PR2/PR3 valide")
            continue

        png_path = json_path.with_suffix(".png")
        if not png_path.is_file():
            print(f"  Ignore {json_path.name} : PNG manquant")
            continue

        img = imread_unicode(png_path, cv2.IMREAD_COLOR)
        if img is None:
            print(f"  Ignore {png_path.name} : lecture impossible")
            continue

        tiles.append(
            {
                "name": json_path.stem,
                "meta": meta,
                "prs": {
                    k: (float(v["longitude"]), float(v["latitude"]))
                    for k, v in prs.items()
                },
                "image": img,
            }
        )
        print(f"  OK {json_path.name} + {png_path.name}")
    return tiles


def detect_pr_pixel_candidates(img_bgr: np.ndarray) -> list[tuple[float, float]]:
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    min_r = max(6, int(min(h, w) * 0.002))
    max_r = max(min_r + 4, int(min(h, w) * 0.012))

    candidates: list[tuple[float, float, float]] = []
    circles = cv2.HoughCircles(
        blur,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(20, min_r * 3),
        param1=120,
        param2=28,
        minRadius=min_r,
        maxRadius=max_r,
    )
    if circles is not None:
        for c in circles[0]:
            x, y, r = float(c[0]), float(c[1]), float(c[2])
            score = _score_pr_circle(gray, x, y, r)
            if score > 0.35:
                candidates.append((x, y, score))

    _, binary = cv2.threshold(blur, 60, 255, cv2.THRESH_BINARY_INV)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < math.pi * min_r**2 or area > math.pi * max_r**2 * 1.8:
            continue
        (cx, cy), radius = cv2.minEnclosingCircle(cnt)
        if radius < min_r or radius > max_r:
            continue
        circ = area / (math.pi * radius**2 + 1e-6)
        if circ < 0.55:
            continue
        score = _score_pr_circle(gray, cx, cy, radius) * circ
        if score > 0.35:
            candidates.append((float(cx), float(cy), float(score)))

    candidates.sort(key=lambda t: t[2], reverse=True)
    kept: list[tuple[float, float]] = []
    for x, y, _s in candidates:
        if any(math.hypot(x - kx, y - ky) < min_r * 2.5 for kx, ky in kept):
            continue
        kept.append((x, y))
        if len(kept) >= 12:
            break
    return kept


def _score_pr_circle(gray: np.ndarray, x: float, y: float, r: float) -> float:
    h, w = gray.shape
    cx, cy = int(round(x)), int(round(y))
    if cx < 2 or cy < 2 or cx >= w - 2 or cy >= h - 2:
        return 0.0
    rr = max(2, int(round(r)))
    y0, y1 = max(0, cy - rr * 2), min(h, cy + rr * 2 + 1)
    x0, x1 = max(0, cx - rr * 2), min(w, cx + rr * 2 + 1)
    roi = gray[y0:y1, x0:x1]
    if roi.size == 0:
        return 0.0
    yy, xx = np.ogrid[y0:y1, x0:x1]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    core = roi[dist <= rr * 0.35]
    ring = roi[(dist >= rr * 0.55) & (dist <= rr * 1.05)]
    outside = roi[(dist >= rr * 1.2) & (dist <= rr * 1.8)]
    if core.size == 0 or ring.size == 0:
        return 0.0
    core_m = float(np.mean(core))
    ring_m = float(np.mean(ring))
    out_m = float(np.mean(outside)) if outside.size else 200.0
    contrast = (out_m - ring_m) / 255.0
    dark_core = (180 - core_m) / 255.0
    return float(np.clip(0.55 * contrast + 0.45 * dark_core, 0.0, 1.0))


def match_prs_to_pixels(
    prs: dict[str, tuple[float, float]],
    candidates: list[tuple[float, float]],
) -> dict[str, tuple[float, float]] | None:
    """Apparie PR GPS ↔ pixels via similitude du triangle (Y image inversee)."""
    if len(candidates) < 3:
        return None

    labels = ["PR1", "PR2", "PR3"]
    gps_m = np.float32([lonlat_to_mercator(*prs[k]) for k in labels])
    gps_c = gps_m - gps_m.mean(axis=0)

    ranked = candidates[:8]
    best = None
    best_err = float("inf")

    for trio in permutations(range(len(ranked)), 3):
        pts = np.float32([ranked[i] for i in trio])
        pts_geo = pts.copy()
        pts_geo[:, 1] *= -1.0
        pts_c = pts_geo - pts_geo.mean(axis=0)

        M, _ = cv2.estimateAffinePartial2D(
            pts_c.reshape(3, 1, 2),
            gps_c.reshape(3, 1, 2),
            method=cv2.LMEDS,
        )
        if M is None:
            continue
        ones = np.ones((3, 1), dtype=np.float32)
        pred = (M @ np.hstack([pts_c, ones]).T).T
        err = float(np.mean(np.sum((pred - gps_c) ** 2, axis=1)))

        area = abs(
            (pts[1, 0] - pts[0, 0]) * (pts[2, 1] - pts[0, 1])
            - (pts[1, 1] - pts[0, 1]) * (pts[2, 0] - pts[0, 0])
        )
        if area < 200:
            continue
        if err < best_err:
            best_err = err
            best = {labels[i]: (float(pts[i, 0]), float(pts[i, 1])) for i in range(3)}

    if best is None or best_err > 250.0:
        return None
    return best


def estimate_mpp(tiles, pixel_prs) -> float:
    scales = []
    for tile in tiles:
        name = tile["name"]
        if name not in pixel_prs:
            continue
        prs, pix = tile["prs"], pixel_prs[name]
        for a, b in (("PR1", "PR2"), ("PR2", "PR3"), ("PR3", "PR1")):
            d_m = haversine_m(prs[a][0], prs[a][1], prs[b][0], prs[b][1])
            d_px = math.hypot(pix[a][0] - pix[b][0], pix[a][1] - pix[b][1])
            if d_px > 1 and d_m > 0.5:
                scales.append(d_m / d_px)
    return float(np.median(scales)) if scales else 0.05


def build_canvas_bounds(tiles, margin_m: float = 20.0):
    xs, ys = [], []
    for tile in tiles:
        for lon, lat in tile["prs"].values():
            x, y = lonlat_to_mercator(lon, lat)
            xs.append(x)
            ys.append(y)
    return min(xs) - margin_m, min(ys) - margin_m, max(xs) + margin_m, max(ys) + margin_m


def make_background_transparent(
    img_bgr: np.ndarray,
    white_thr: int = 248,
    soft_thr: int = 205,
) -> np.ndarray:
    """
    Convertit le fond clair (blanc / pale / faible saturation) en alpha.
    Conserve les traits sombres et les couleurs de reseaux (bleu/rouge/etc.).
    """
    bgra = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2BGRA)
    b = bgra[:, :, 0].astype(np.float32)
    g = bgra[:, :, 1].astype(np.float32)
    r = bgra[:, :, 2].astype(np.float32)

    lum = 0.114 * b + 0.587 * g + 0.299 * r
    mx = np.maximum(np.maximum(b, g), r)
    mn = np.minimum(np.minimum(b, g), r)
    sat = np.divide(mx - mn, mx, out=np.zeros_like(mx), where=mx > 1.0)

    # Encre = obscurite OU couleur (lignes reseau)
    span = max(1.0, float(white_thr - soft_thr))
    darkness = np.clip((white_thr - lum) / span, 0.0, 1.0)
    colorfulness = np.clip(sat * 2.8, 0.0, 1.0)
    ink = np.maximum(darkness, colorfulness)

    alpha = (ink * 255.0).astype(np.uint8)
    alpha[lum >= white_thr] = 0
    # Fonds tres pales peu satures : quasi transparents
    pale = (lum >= soft_thr) & (sat < 0.12)
    alpha[pale] = np.minimum(alpha[pale], ((1.0 - (lum[pale] - soft_thr) / span) * 40.0).astype(np.uint8))

    out = bgra.copy()
    out[:, :, 3] = alpha
    return out


def feather_alpha(bgra: np.ndarray, width: int = 25) -> np.ndarray:
    h, w = bgra.shape[:2]
    if h < 3 or w < 3:
        return bgra
    alpha = bgra[:, :, 3].astype(np.float32) / 255.0
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.minimum.reduce([xx, yy, w - 1 - xx, h - 1 - yy]).astype(np.float32)
    fade = np.clip(dist / max(1, width), 0.0, 1.0)
    out = bgra.copy()
    out[:, :, 3] = (alpha * fade * 255.0).astype(np.uint8)
    return out


def inset_alpha_border(bgra: np.ndarray, inset: int = 5) -> np.ndarray:
    """
    Rogne le masque alpha de `inset` pixels sur le pourtour (sans deplacer
    les coordonnees image / PR) pour supprimer les bandes de contour.
    """
    if inset <= 0:
        return bgra
    h, w = bgra.shape[:2]
    if h <= 2 * inset or w <= 2 * inset:
        return bgra

    out = bgra.copy()
    alpha = out[:, :, 3]

    # Inset rectangulaire : 5 px haut/bas/gauche/droite
    alpha[:inset, :] = 0
    alpha[-inset:, :] = 0
    alpha[:, :inset] = 0
    alpha[:, -inset:] = 0

    # Legere erosion pour nettoyer les residus de bord
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    out[:, :, 3] = cv2.erode(alpha, kernel, iterations=1)
    return out


def project_points_to_canvas(gps_prs, min_x, max_y, mpp):
    out = {}
    for k, (lon, lat) in gps_prs.items():
        mx, my = lonlat_to_mercator(lon, lat)
        out[k] = ((mx - min_x) / mpp, (max_y - my) / mpp)
    return out


def multiply_composite(dst: np.ndarray, src: np.ndarray) -> None:
    """
    Fusion Multiply + alpha :
    - fond transparent (traite comme blanc) ne masque rien
    - traits sombres/couleurs des deux dalles s'additionnent (produit)
    """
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

    # Absent = blanc pour le produit (n'assombrit pas)
    s_eff = s[:, :, :3] * sa + 255.0 * (1.0 - sa)
    d_eff = d[:, :, :3] * da + 255.0 * (1.0 - da)
    mult = s_eff * d_eff / 255.0

    out_a = 1.0 - (1.0 - sa) * (1.0 - da)
    # Melange : multiply la ou les deux couches ont de l'encre,
    # sinon conserve la couche presente (equivalent over sur fond transparent)
    both = (sa > 0.05) & (da > 0.05)
    over_rgb = s[:, :, :3] * sa + d[:, :, :3] * da * (1.0 - sa)
    over_rgb = np.where(out_a > 1e-6, over_rgb / np.maximum(out_a, 1e-6), 0.0)

    out_rgb = np.where(both, mult, over_rgb)

    out = dst[y0:y1, x0:x1]
    out[:, :, :3] = np.clip(out_rgb, 0, 255).astype(np.uint8)
    out[:, :, 3] = np.clip(out_a[:, :, 0] * 255.0, 0, 255).astype(np.uint8)


def assemble(tiles, pixel_prs, mpp=None, feather=30, inset=5):
    usable = [t for t in tiles if t["name"] in pixel_prs]
    if not usable:
        raise RuntimeError("Aucune dalle avec PR pixels apparies.")

    if mpp is None:
        mpp = max(estimate_mpp(usable, pixel_prs), 0.04)
    print(f"  Echelle canevas : {mpp:.4f} m/px", flush=True)

    min_x, min_y, max_x, max_y = build_canvas_bounds(usable)
    width_m, height_m = max_x - min_x, max_y - min_y
    canvas_w = int(math.ceil(width_m / mpp))
    canvas_h = int(math.ceil(height_m / mpp))

    max_side = 8000
    if canvas_w > max_side or canvas_h > max_side:
        scale = max(canvas_w / max_side, canvas_h / max_side)
        mpp *= scale
        canvas_w = int(math.ceil(width_m / mpp))
        canvas_h = int(math.ceil(height_m / mpp))

    print(f"  Canevas : {canvas_w}x{canvas_h} px", flush=True)
    print(f"  Inset bordure alpha : {inset} px", flush=True)
    canvas = np.zeros((canvas_h, canvas_w, 4), dtype=np.uint8)

    for tile in usable:
        name = tile["name"]
        pix = pixel_prs[name]
        gps = tile["prs"]
        dst_pts = project_points_to_canvas(gps, min_x, max_y, mpp)

        src = np.float32([pix["PR1"], pix["PR2"], pix["PR3"]])
        dst = np.float32([dst_pts["PR1"], dst_pts["PR2"], dst_pts["PR3"]])
        M = cv2.getAffineTransform(src, dst)

        bgra = make_background_transparent(tile["image"])
        bgra = inset_alpha_border(bgra, inset=inset)
        bgra = feather_alpha(bgra, width=feather)
        warped = cv2.warpAffine(
            bgra,
            M,
            (canvas_w, canvas_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )
        multiply_composite(canvas, warped)
        print(f"  Fusionne {name} [fond transparent + multiply + inset]", flush=True)

    rgb = canvas[:, :, :3].copy()
    a = canvas[:, :, 3]
    rgb[a == 0] = 255
    final = canvas.copy()
    final[:, :, :3] = rgb
    final[:, :, 3] = np.where(a > 0, np.maximum(a, 200), 0).astype(np.uint8)

    corners_ll = {
        "top_left": mercator_to_lonlat(min_x, max_y),
        "top_right": mercator_to_lonlat(max_x, max_y),
        "bottom_right": mercator_to_lonlat(max_x, min_y),
        "bottom_left": mercator_to_lonlat(min_x, min_y),
    }
    meta = {
        "crs": "EPSG:4326",
        "projected_crs": "EPSG:3857",
        "meters_per_pixel": mpp,
        "canvas_size_px": {"width": canvas_w, "height": canvas_h},
        "bounds_wgs84": {
            "west": corners_ll["bottom_left"][0],
            "south": corners_ll["bottom_left"][1],
            "east": corners_ll["top_right"][0],
            "north": corners_ll["top_right"][1],
        },
        "maplibre_coordinates": [
            list(corners_ll["top_left"]),
            list(corners_ll["top_right"]),
            list(corners_ll["bottom_right"]),
            list(corners_ll["bottom_left"]),
        ],
        "tiles": [t["name"] for t in usable],
    }
    return final, meta


def write_world_file(png_path: Path, meta: dict) -> Path:
    b = meta["bounds_wgs84"]
    w = meta["canvas_size_px"]["width"]
    h = meta["canvas_size_px"]["height"]
    a = (b["east"] - b["west"]) / w
    e = (b["south"] - b["north"]) / h
    c = b["west"] + a / 2
    f = b["north"] + e / 2
    pgw = png_path.with_suffix(".pgw")
    pgw.write_text(f"{a}\n0.0\n0.0\n{e}\n{c}\n{f}\n", encoding="utf-8")
    return pgw


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Assemble les dalles DICT ayant PR1/PR2/PR3 valides."
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "export",
    )
    parser.add_argument("-o", "--output", type=Path, default=None)
    parser.add_argument("--mpp", type=float, default=None)
    parser.add_argument("--feather", type=int, default=30)
    parser.add_argument(
        "--inset",
        type=int,
        default=5,
        help="Rognage alpha du pourtour de chaque dalle (px)",
    )
    args = parser.parse_args(argv)

    export_dir = args.input.resolve()
    out_dir = (args.output or export_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not export_dir.is_dir():
        print(f"Erreur : dossier introuvable {export_dir}", file=sys.stderr)
        return 1

    print(f"--- Assemblage DICT (strict PR) depuis {export_dir} ---", flush=True)
    tiles = load_tiles(export_dir)
    if not tiles:
        print("Aucune dalle avec PR1/PR2/PR3 valides.", file=sys.stderr)
        return 1

    print("\nAppariement PR GPS <-> pixels image...", flush=True)
    pixel_prs = {}
    for tile in tiles:
        cands = detect_pr_pixel_candidates(tile["image"])
        matched = match_prs_to_pixels(tile["prs"], cands)
        if matched is None:
            print(
                f"  Ignore {tile['name']} : appariement PR pixels echoue",
                flush=True,
            )
            continue
        pixel_prs[tile["name"]] = matched
        print(
            f"  OK {tile['name']} : "
            + ", ".join(
                f"{k}=({v[0]:.1f},{v[1]:.1f})" for k, v in sorted(matched.items())
            ),
            flush=True,
        )

    if not pixel_prs:
        print("Impossible d'apparier les PR.", file=sys.stderr)
        return 1

    print("\nAssemblage...", flush=True)
    canvas, meta = assemble(
        tiles, pixel_prs, mpp=args.mpp, feather=args.feather, inset=args.inset
    )
    meta["detected_pr_pixels"] = {
        name: {k: [float(v[0]), float(v[1])] for k, v in prs.items()}
        for name, prs in pixel_prs.items()
    }

    png_path = out_dir / "plan_de_synthese_assemble.png"
    if not imwrite_unicode(png_path, canvas):
        print(f"Erreur ecriture PNG : {png_path}", file=sys.stderr)
        return 1
    print(f"\n  PNG : {png_path}", flush=True)

    json_path = out_dir / "plan_de_synthese_assemble.json"
    json_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  JSON : {json_path}", flush=True)

    pgw_path = write_world_file(png_path, meta)
    print(f"  PGW  : {pgw_path}", flush=True)
    print("\n--- Assemblage termine ---", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
