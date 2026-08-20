#!/usr/bin/env python3
"""
Verite terrain cadastre (API Etalab / IGN) pour verrouiller le recalage DICT.

Interroge apicarto.ign.fr sur la BBox V1 Enedis, extrait les parcelles
(cible : 0723, 0034, 0638), leurs sommets / centroides en WGS84 et Lambert-93,
et montre comment s'en servir comme GCP millimetriques.

Usage :
  py scripts/test_cadastre_api_groundtruth.py
  py scripts/test_cadastre_api_groundtruth.py --code-insee 33065
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from pyproj import Transformer

CADASTRE_API = "https://apicarto.ign.fr/api/cadastre/parcelle"
CADASTRE_COMMUNE_API = "https://apicarto.ign.fr/api/cadastre/commune"
USER_AGENT = "dict-merger/cadastre-groundtruth"

# Parcelles lisibles sur le plan Enedis (Bouliac / Gironde)
TARGET_PARCELS = ("0723", "0034", "0638", "723", "34", "638")

# BBox V1 Enedis (fallback si JSON assemble absent)
DEFAULT_ENEDIS_BBOX = {
    "west": -0.5030606630568238,
    "south": 44.82295756722895,
    "east": -0.5002583369431762,
    "north": 44.82410743051102,
}


@dataclass
class ParcelTruth:
    id: str
    numero: str
    section: str
    code_dep: str
    code_com: str
    commune: str
    contenance_m2: float | None
    n_vertices: int
    centroid_wgs84: dict[str, float]
    centroid_l93: dict[str, float]
    bbox_wgs84: dict[str, float]
    bbox_l93: dict[str, float]
    width_m: float
    height_m: float
    area_shoelace_m2: float
    vertices_wgs84: list[list[float]]
    vertices_l93: list[list[float]]
    anchor_corners_l93: dict[str, dict[str, float]] = field(default_factory=dict)


def _to_l93() -> Transformer:
    return Transformer.from_crs("EPSG:4326", "EPSG:2154", always_xy=True)


def _to_wgs() -> Transformer:
    return Transformer.from_crs("EPSG:2154", "EPSG:4326", always_xy=True)


def load_enedis_bbox(root: Path) -> dict[str, float]:
    """Charge la BBox V1 depuis le plan assemble Enedis si disponible."""
    candidates = [
        root / ".workdir" / "test_cadastre_match" / "enedis" / "plan_de_synthese_assemble.json",
        root / ".workdir" / "ai_matcher" / "enedis" / "plan_de_synthese_assemble.json",
        root / "export" / "plan_de_synthese_assemble.json",
    ]
    for path in candidates:
        if not path.is_file():
            continue
        meta = json.loads(path.read_text(encoding="utf-8"))
        b = meta.get("bounds_wgs84")
        if b and all(k in b for k in ("west", "south", "east", "north")):
            print(f"  BBox V1 Enedis : {path}", flush=True)
            return {
                "west": float(b["west"]),
                "south": float(b["south"]),
                "east": float(b["east"]),
                "north": float(b["north"]),
            }
    print("  BBox V1 : fallback coordonnees Bouliac (assemble absent)", flush=True)
    return dict(DEFAULT_ENEDIS_BBOX)


def fetch_parcels_by_geom(
    bounds: dict[str, float],
    pad_frac: float = 0.15,
    timeout_s: float = 60.0,
) -> dict:
    """GET apicarto parcelle avec polygone WGS84."""
    w, s = float(bounds["west"]), float(bounds["south"])
    e, n = float(bounds["east"]), float(bounds["north"])
    dx = (e - w) * pad_frac
    dy = (n - s) * pad_frac
    ring = [
        [w - dx, s - dy],
        [e + dx, s - dy],
        [e + dx, n + dy],
        [w - dx, n + dy],
        [w - dx, s - dy],
    ]
    geom = {"type": "Polygon", "coordinates": [ring]}
    qs = urllib.parse.urlencode({"geom": json.dumps(geom, separators=(",", ":"))})
    url = f"{CADASTRE_API}?{qs}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if data.get("type") != "FeatureCollection":
        raise RuntimeError(f"Reponse inattendue : {data.get('type')}")
    return data


def fetch_parcels_by_insee(
    code_insee: str,
    section: str | None = None,
    numero: str | None = None,
    timeout_s: float = 60.0,
) -> dict:
    """GET apicarto parcelle par code INSEE (+ section/numero optionnels)."""
    params: dict[str, str] = {"code_insee": code_insee}
    if section:
        params["section"] = section
    if numero:
        params["numero"] = numero.zfill(4)
    qs = urllib.parse.urlencode(params)
    url = f"{CADASTRE_API}?{qs}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if data.get("type") != "FeatureCollection":
        raise RuntimeError(f"Reponse inattendue : {data.get('type')}")
    return data


def _rings_from_geom(geom: dict) -> list[list[list[float]]]:
    gtype = geom.get("type")
    coords = geom.get("coordinates") or []
    if gtype == "Polygon":
        return [coords[0]] if coords else []
    if gtype == "MultiPolygon":
        return [poly[0] for poly in coords if poly]
    return []


def _shoelace_area(ring_xy: list[tuple[float, float]]) -> float:
    if len(ring_xy) < 3:
        return 0.0
    pts = ring_xy
    if pts[0] != pts[-1]:
        pts = pts + [pts[0]]
    a = 0.0
    for i in range(len(pts) - 1):
        x1, y1 = pts[i]
        x2, y2 = pts[i + 1]
        a += x1 * y2 - x2 * y1
    return abs(a) * 0.5


def _centroid(ring_xy: list[tuple[float, float]]) -> tuple[float, float]:
    if not ring_xy:
        return 0.0, 0.0
    pts = ring_xy[:-1] if ring_xy[0] == ring_xy[-1] and len(ring_xy) > 1 else ring_xy
    # Centroide polygonal (aire ponderee) ; fallback moyenne
    if len(pts) < 3:
        return (
            sum(p[0] for p in pts) / len(pts),
            sum(p[1] for p in pts) / len(pts),
        )
    closed = pts + [pts[0]]
    a = 0.0
    cx = 0.0
    cy = 0.0
    for i in range(len(closed) - 1):
        x1, y1 = closed[i]
        x2, y2 = closed[i + 1]
        cross = x1 * y2 - x2 * y1
        a += cross
        cx += (x1 + x2) * cross
        cy += (y1 + y2) * cross
    a *= 0.5
    if abs(a) < 1e-9:
        return (
            sum(p[0] for p in pts) / len(pts),
            sum(p[1] for p in pts) / len(pts),
        )
    return cx / (6.0 * a), cy / (6.0 * a)


def _normalize_numero(num: str | int | None) -> str:
    if num is None:
        return ""
    s = str(num).strip()
    digits = "".join(ch for ch in s if ch.isdigit())
    return digits.zfill(4) if digits else s


def feature_to_truth(feat: dict, to_l93: Transformer) -> ParcelTruth | None:
    props = feat.get("properties") or {}
    geom = feat.get("geometry") or {}
    rings = _rings_from_geom(geom)
    if not rings:
        return None
    # Anneau exterieur
    ring_wgs = [(float(lon), float(lat)) for lon, lat in rings[0]]
    # Dedup dernier point ferme
    if len(ring_wgs) > 1 and ring_wgs[0] == ring_wgs[-1]:
        open_ring = ring_wgs[:-1]
    else:
        open_ring = ring_wgs

    ring_l93 = [to_l93.transform(lon, lat) for lon, lat in open_ring]
    ring_l93_t = [(float(x), float(y)) for x, y in ring_l93]

    xs = [p[0] for p in ring_l93_t]
    ys = [p[1] for p in ring_l93_t]
    lons = [p[0] for p in open_ring]
    lats = [p[1] for p in open_ring]

    cx_l93, cy_l93 = _centroid(ring_l93_t)
    # Centroide WGS via L93 (plus stable metrique)
    to_wgs = _to_wgs()
    cx_w, cy_w = to_wgs.transform(cx_l93, cy_l93)

    width_m = max(xs) - min(xs) if xs else 0.0
    height_m = max(ys) - min(ys) if ys else 0.0
    area = _shoelace_area(ring_l93_t + [ring_l93_t[0]] if ring_l93_t else [])

    # Coins AABB L93 (ancres de verrouillage)
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    corners = {
        "NW": {"x": xmin, "y": ymax},
        "NE": {"x": xmax, "y": ymax},
        "SE": {"x": xmax, "y": ymin},
        "SW": {"x": xmin, "y": ymin},
    }

    numero = _normalize_numero(props.get("numero") or props.get("numero_parcelle"))
    section = str(props.get("section") or "").strip()
    code_dep = str(props.get("code_dep") or "")
    code_com = str(props.get("code_com") or props.get("commune") or "")
    fid = str(props.get("id") or f"{code_dep}{code_com}{section}{numero}")

    contenance = props.get("contenance")
    try:
        contenance_f = float(contenance) if contenance is not None else None
    except (TypeError, ValueError):
        contenance_f = None

    return ParcelTruth(
        id=fid,
        numero=numero,
        section=section,
        code_dep=code_dep,
        code_com=code_com,
        commune=str(props.get("nom_com") or props.get("commune") or ""),
        contenance_m2=contenance_f,
        n_vertices=len(open_ring),
        centroid_wgs84={"longitude": float(cx_w), "latitude": float(cy_w)},
        centroid_l93={"x": float(cx_l93), "y": float(cy_l93)},
        bbox_wgs84={
            "west": min(lons),
            "south": min(lats),
            "east": max(lons),
            "north": max(lats),
        },
        bbox_l93={
            "xmin": xmin,
            "ymin": ymin,
            "xmax": xmax,
            "ymax": ymax,
        },
        width_m=float(width_m),
        height_m=float(height_m),
        area_shoelace_m2=float(area),
        vertices_wgs84=[[lon, lat] for lon, lat in open_ring],
        vertices_l93=[[x, y] for x, y in ring_l93_t],
        anchor_corners_l93=corners,
    )


def filter_target_parcels(
    truths: list[ParcelTruth],
    targets: tuple[str, ...] = TARGET_PARCELS,
    bounds: dict[str, float] | None = None,
) -> list[ParcelTruth]:
    want = {_normalize_numero(t) for t in targets}
    hit = [p for p in truths if p.numero in want]
    if not hit:
        want2 = {t.lstrip("0") or "0" for t in want}
        hit = [p for p in truths if (p.numero.lstrip("0") or "0") in want2]
    if bounds and hit:
        in_bbox = []
        for p in hit:
            lon = p.centroid_wgs84["longitude"]
            lat = p.centroid_wgs84["latitude"]
            if (
                bounds["west"] <= lon <= bounds["east"]
                and bounds["south"] <= lat <= bounds["north"]
            ):
                in_bbox.append(p)
        if in_bbox:
            return in_bbox
        # Elargit legerement si aucune pile au centre
        pad_lon = 0.002
        pad_lat = 0.0015
        for p in hit:
            lon = p.centroid_wgs84["longitude"]
            lat = p.centroid_wgs84["latitude"]
            if (
                bounds["west"] - pad_lon <= lon <= bounds["east"] + pad_lon
                and bounds["south"] - pad_lat <= lat <= bounds["north"] + pad_lat
            ):
                in_bbox.append(p)
        if in_bbox:
            return in_bbox
    return hit


def print_parcel(p: ParcelTruth, highlight: bool = False) -> None:
    tag = " ★ CIBLE" if highlight else ""
    print(
        f"\n  Parcelle {p.section} {p.numero}  (id={p.id}){tag}",
        flush=True,
    )
    if p.commune:
        print(f"    Commune : {p.commune} ({p.code_dep}{p.code_com})", flush=True)
    print(
        f"    Vertices : {p.n_vertices}  |  "
        f"emprise L93 : {p.width_m:.2f} × {p.height_m:.2f} m  |  "
        f"aire ≈ {p.area_shoelace_m2:.1f} m²"
        + (
            f"  (contenance API {p.contenance_m2:.0f} m²)"
            if p.contenance_m2
            else ""
        ),
        flush=True,
    )
    c = p.centroid_wgs84
    cl = p.centroid_l93
    print(
        f"    Centroide WGS84 : lon={c['longitude']:.8f}  lat={c['latitude']:.8f}",
        flush=True,
    )
    print(
        f"    Centroide L93   : X={cl['x']:.3f}  Y={cl['y']:.3f}",
        flush=True,
    )
    print("    Coins AABB L93 (ancres de verrouillage) :", flush=True)
    for name, xy in p.anchor_corners_l93.items():
        print(f"      {name}: X={xy['x']:.3f}  Y={xy['y']:.3f}", flush=True)
    # Premiers sommets du polygone
    print("    Sommets polygone (L93, apercu) :", flush=True)
    for i, (x, y) in enumerate(p.vertices_l93[:6]):
        print(f"      [{i}] X={x:.3f}  Y={y:.3f}", flush=True)
    if len(p.vertices_l93) > 6:
        print(f"      … +{len(p.vertices_l93) - 6} sommets", flush=True)


def explain_anchoring(targets: list[ParcelTruth]) -> None:
    print("\n=== Ancrage millimetrique (Ground Truth → raster PDF) ===", flush=True)
    print(
        "Les sommets / centroides ci-dessus sont la verite terrain IGN.\n"
        "Pour verrouiller le recalage du plan Enedis :\n"
        "  1. Localiser sur le raster PDF le meme coin de parcelle (croix, angle de batiment).\n"
        "  2. Associer pixel (u,v) ↔ coordonnee L93 (X,Y) du sommet API.\n"
        "  3. Avec ≥ 3 paires non alignees, estimer une affine PDF→L93 (RMS cm/mm).\n"
        "  4. Projeter les 4 coins du plan en WGS84 via cette affine.\n",
        flush=True,
    )
    if not targets:
        print(
            "  (Aucune parcelle cible 0723/0034/0638 trouvee — "
            "utiliser n'importe quels coins de parcelles listes ci-dessus.)",
            flush=True,
        )
        return

    print("  Exemple de GCP proposes (centroides des parcelles cibles) :", flush=True)
    for i, p in enumerate(targets, 1):
        cl = p.centroid_l93
        print(
            f"    GCP{i}  section={p.section} n°={p.numero}  "
            f"L93=({cl['x']:.3f}, {cl['y']:.3f})  "
            f"← a apparier au centroide visible sur le PDF",
            flush=True,
        )
    # Matrice d'ancrage coins
    print("\n  Ancres coins (AABB) — precises pour un fit RANSAC :", flush=True)
    for p in targets:
        for name, xy in p.anchor_corners_l93.items():
            print(
                f"    {p.section}{p.numero}-{name}  X={xy['x']:.3f}  Y={xy['y']:.3f}",
                flush=True,
            )


def main(argv: list[str] | None = None) -> int:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Ground truth cadastre API pour recalage DICT Enedis."
    )
    parser.add_argument(
        "--code-insee",
        type=str,
        default=None,
        help="Code INSEE commune (ex. 33065 Bouliac) — complete la requete geom",
    )
    parser.add_argument(
        "--bbox-json",
        type=Path,
        default=None,
        help="JSON contenant bounds_wgs84 (sinon plan assemble Enedis)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=root / ".workdir" / "cadastre_groundtruth",
    )
    parser.add_argument(
        "--targets",
        type=str,
        default="0723,0034,0638",
        help="Numeros de parcelles cibles (separes par virgule)",
    )
    args = parser.parse_args(argv)

    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    targets_tuple = tuple(
        t.strip() for t in args.targets.split(",") if t.strip()
    ) or TARGET_PARCELS

    print("--- test_cadastre_api_groundtruth ---", flush=True)

    if args.bbox_json and args.bbox_json.is_file():
        raw = json.loads(args.bbox_json.read_text(encoding="utf-8"))
        bounds = raw.get("bounds_wgs84") or raw
        bounds = {
            "west": float(bounds["west"]),
            "south": float(bounds["south"]),
            "east": float(bounds["east"]),
            "north": float(bounds["north"]),
        }
        print(f"  BBox : {args.bbox_json}", flush=True)
    else:
        bounds = load_enedis_bbox(root)

    print(
        f"  Emprise requete : W={bounds['west']:.6f} S={bounds['south']:.6f} "
        f"E={bounds['east']:.6f} N={bounds['north']:.6f}",
        flush=True,
    )
    print(f"  Parcelles cibles : {', '.join(targets_tuple)}", flush=True)

    # 1) Requete geometrique
    print("\n[1] Interrogation API Cadastre (geom Polygon)…", flush=True)
    try:
        fc = fetch_parcels_by_geom(bounds)
    except urllib.error.HTTPError as exc:
        print(f"  HTTP {exc.code} : {exc.reason}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"  Erreur API : {exc}", file=sys.stderr)
        return 1

    n_feat = len(fc.get("features") or [])
    print(f"  → {n_feat} parcelle(s) dans l'emprise", flush=True)

    # 2) Optionnel : enrichir via code INSEE pour les cibles manquantes
    if args.code_insee:
        print(
            f"\n[1b] Complement code_insee={args.code_insee} pour cibles…",
            flush=True,
        )
        for num in targets_tuple:
            try:
                extra = fetch_parcels_by_insee(args.code_insee, numero=num)
                extra_n = len(extra.get("features") or [])
                if extra_n:
                    print(f"  → n°{num.zfill(4)} : {extra_n} feature(s)", flush=True)
                    fc.setdefault("features", []).extend(extra.get("features") or [])
            except Exception as exc:
                print(f"  [warn] n°{num} : {exc}", flush=True)

    # Dedup par id
    seen_ids: set[str] = set()
    unique_feats: list[dict] = []
    for feat in fc.get("features") or []:
        props = feat.get("properties") or {}
        fid = str(
            props.get("id")
            or f"{props.get('section')}-{props.get('numero')}-"
            f"{props.get('code_dep')}{props.get('code_com')}"
        )
        if fid in seen_ids:
            continue
        seen_ids.add(fid)
        unique_feats.append(feat)

    # 3) Extraction sommets / centroides
    print("\n[2] Extraction sommets WGS84 + Lambert-93…", flush=True)
    to_l93 = _to_l93()
    truths: list[ParcelTruth] = []
    for feat in unique_feats:
        t = feature_to_truth(feat, to_l93)
        if t:
            truths.append(t)

    truths.sort(key=lambda p: (p.section, p.numero))
    print(f"  → {len(truths)} polygone(s) exploitables", flush=True)

    # 4) Cibles
    hits = filter_target_parcels(truths, targets_tuple, bounds=bounds)
    print(
        f"\n[3] Parcelles cibles trouvees : {len(hits)} / {len(targets_tuple)}",
        flush=True,
    )
    if hits:
        for p in hits:
            print_parcel(p, highlight=True)
    else:
        print(
            "  Aucune des parcelles 0723 / 0034 / 0638 dans l'emprise.\n"
            "  Affichage des 8 plus grandes parcelles comme ancres alternatives :",
            flush=True,
        )
        alt = sorted(truths, key=lambda p: p.area_shoelace_m2, reverse=True)[:8]
        for p in alt:
            print_parcel(p, highlight=False)

    # Apercu global
    print("\n[4] Inventaire (section + numero) :", flush=True)
    inventory = [f"{p.section}{p.numero}" for p in truths]
    # Groupe par 10
    for i in range(0, len(inventory), 12):
        print("   " + ", ".join(inventory[i : i + 12]), flush=True)

    explain_anchoring(hits)

    # Export JSON
    payload = {
        "source_api": CADASTRE_API,
        "bounds_query_wgs84": bounds,
        "n_parcels": len(truths),
        "targets_requested": list(targets_tuple),
        "targets_found": [asdict(p) for p in hits],
        "all_parcels": [asdict(p) for p in truths],
        "anchor_gcps_l93": [
            {
                "label": f"{p.section}{p.numero}-centroid",
                "x": p.centroid_l93["x"],
                "y": p.centroid_l93["y"],
                "longitude": p.centroid_wgs84["longitude"],
                "latitude": p.centroid_wgs84["latitude"],
            }
            for p in (hits or truths[:5])
        ],
    }
    out_json = out_dir / "cadastre_groundtruth.json"
    out_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nRapport JSON : {out_json}", flush=True)
    print("--- Termine ---", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
