#!/usr/bin/env python3
"""
Detection automatique du systeme de projection (cartouche PDF).

Detecte :
  - Lambert 93 (RGF93)          -> EPSG:2154
  - CC42..CC50 (Conique 9 zones)-> EPSG:3942..3950
  - WGS84 / Pseudo-Mercator     -> EPSG:3857
  - WGS84 geographique          -> EPSG:4326
  - Lambert II etendu (NTF)     -> EPSG:27572

Verifie la coherence des valeurs numeriques (et corrige X/Y invertes).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    fitz = None  # type: ignore

from pyproj import Transformer

# --- Plages typiques France metropolitaine (metres projetes / degres) ---
# (xmin, xmax, ymin, ymax) pour (Easting, Northing)
CRS_RANGES: dict[int, tuple[float, float, float, float]] = {
    2154: (100_000.0, 1_300_000.0, 6_000_000.0, 7_200_000.0),
    27572: (0.0, 1_300_000.0, 1_500_000.0, 2_800_000.0),
    3857: (-200_000.0, 1_200_000.0, 5_000_000.0, 6_800_000.0),
    4326: (-10.0, 15.0, 40.0, 52.0),  # lon, lat France
}
for _cc in range(42, 51):
    # CC42..CC50 : X ~ 1.4e6..1.8e6, Y ~ zone*1e5 + offset (~4e6..5e6)
    CRS_RANGES[3900 + _cc] = (1_300_000.0, 1_900_000.0, 3_500_000.0, 5_500_000.0)

CRS_NAMES: dict[int, str] = {
    2154: "RGF93 / Lambert-93",
    27572: "NTF (Paris) / Lambert zone II etendue",
    3857: "WGS 84 / Pseudo-Mercator",
    4326: "WGS 84",
}
for _cc in range(42, 51):
    CRS_NAMES[3900 + _cc] = f"RGF93 / CC{_cc}"


def _norm(text: str) -> str:
    t = text.lower()
    for a, b in (
        ("é", "e"),
        ("è", "e"),
        ("ê", "e"),
        ("à", "a"),
        ("ù", "u"),
        ("ô", "o"),
        ("î", "i"),
        ("ç", "c"),
        ("’", "'"),
        ("\u00a0", " "),
    ):
        t = t.replace(a, b)
    return " ".join(t.split())


@dataclass
class CrsDetection:
    epsg: int
    name: str
    confidence: float
    method: str
    evidence: list[str] = field(default_factory=list)
    swapped_xy_suggested: bool = False
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _score_hit(evidence: list[str], base: float = 0.55) -> float:
    return min(0.99, base + 0.08 * len(evidence))


def detect_crs_from_text(text: str) -> CrsDetection:
    """
    Analyse le texte cartouche / page et retourne le CRS le plus probable.
    """
    raw = text or ""
    n = _norm(raw)
    candidates: list[CrsDetection] = []

    # 1) EPSG explicite
    for m in re.finditer(r"epsg\s*[:=]?\s*(\d{4,5})", n):
        code = int(m.group(1))
        if code in CRS_NAMES or 3942 <= code <= 3950 or code in (2154, 27572, 3857, 4326):
            name = CRS_NAMES.get(code, f"EPSG:{code}")
            candidates.append(
                CrsDetection(
                    epsg=code,
                    name=name,
                    confidence=0.95,
                    method="explicit_epsg",
                    evidence=[f"EPSG:{code}"],
                )
            )

    # 2) Conique Conforme 9 zones (CC42..CC50)
    for m in re.finditer(r"\bcc\s*[-_]?\s*(4[2-9]|50)\b", n):
        zone = int(m.group(1))
        code = 3900 + zone  # 3942..3950
        candidates.append(
            CrsDetection(
                epsg=code,
                name=CRS_NAMES[code],
                confidence=0.9,
                method="cc_zone_label",
                evidence=[f"CC{zone}"],
            )
        )
    if "conique conforme" in n or "lambert cc" in n or "rgf93cc" in n:
        # Zone inferée depuis un nombre proche si present
        zm = re.search(r"\b(4[2-9]|50)\b", n)
        if zm and not any(c.method == "cc_zone_label" for c in candidates):
            zone = int(zm.group(1))
            code = 3900 + zone
            candidates.append(
                CrsDetection(
                    epsg=code,
                    name=CRS_NAMES[code],
                    confidence=0.75,
                    method="conique_conforme_keyword",
                    evidence=["conique conforme", f"zone~{zone}"],
                )
            )

    # 3) Lambert 93 / RGF93
    l93_hits = []
    if "lambert 93" in n or "lambert-93" in n or "lambert93" in n:
        l93_hits.append("lambert93")
    if "rgf93" in n and "cc" not in n[max(0, n.find("rgf93") - 5) : n.find("rgf93") + 20]:
        # rgf93 seul (sans CC) → souvent L93
        if "cc4" not in n and "conique" not in n:
            l93_hits.append("rgf93")
    if "l93" in n or re.search(r"\blambert\s*93\b", n):
        l93_hits.append("L93")
    if l93_hits:
        candidates.append(
            CrsDetection(
                epsg=2154,
                name=CRS_NAMES[2154],
                confidence=_score_hit(l93_hits, 0.8),
                method="lambert93_keyword",
                evidence=l93_hits,
            )
        )

    # 4) Lambert II etendu
    l2_hits = []
    if "lambert ii" in n or "lambert 2" in n or "lambert ii etendu" in n:
        l2_hits.append("lambert_ii")
    if "ntf" in n and ("lambert" in n or "etendu" in n):
        l2_hits.append("ntf")
    if "27572" in n:
        l2_hits.append("27572")
    if l2_hits:
        candidates.append(
            CrsDetection(
                epsg=27572,
                name=CRS_NAMES[27572],
                confidence=_score_hit(l2_hits, 0.8),
                method="lambert2_keyword",
                evidence=l2_hits,
            )
        )

    # 5) Pseudo-Mercator / Web Mercator
    merc_hits = []
    if "pseudo-mercator" in n or "pseudo mercator" in n:
        merc_hits.append("pseudo-mercator")
    if "web mercator" in n or "epsg:3857" in n or "3857" in n:
        merc_hits.append("3857")
    if "carroyage" in n and ("wgs 84" in n or "wgs84" in n) and "mercator" in n:
        merc_hits.append("carroyage_wgs84_mercator")
    if merc_hits:
        candidates.append(
            CrsDetection(
                epsg=3857,
                name=CRS_NAMES[3857],
                confidence=_score_hit(merc_hits, 0.85),
                method="pseudo_mercator_keyword",
                evidence=merc_hits,
            )
        )

    # 6) WGS84 geographique (lon/lat)
    geo_hits = []
    if re.search(r"\blon\s*:\s*-?\d", n) and re.search(r"\blat\s*:\s*-?\d", n):
        geo_hits.append("lon_lat_labels")
    if ("wgs 84" in n or "wgs84" in n) and "mercator" not in n and "pseudo" not in n:
        geo_hits.append("wgs84")
    if "4326" in n:
        geo_hits.append("4326")
    if geo_hits and not merc_hits:
        candidates.append(
            CrsDetection(
                epsg=4326,
                name=CRS_NAMES[4326],
                confidence=_score_hit(geo_hits, 0.7),
                method="wgs84_geographic",
                evidence=geo_hits,
            )
        )

    if not candidates:
        return CrsDetection(
            epsg=4326,
            name=CRS_NAMES[4326],
            confidence=0.2,
            method="default_wgs84",
            evidence=[],
            notes=["Aucun CRS reconnu dans le cartouche ; defaut EPSG:4326"],
        )

    candidates.sort(key=lambda c: c.confidence, reverse=True)
    best = candidates[0]
    # Si egalite proche EPSG explicite vs label, preferer explicite
    explicits = [c for c in candidates if c.method == "explicit_epsg"]
    if explicits and explicits[0].confidence >= best.confidence - 0.05:
        best = explicits[0]
    return best


def score_xy_in_crs(x: float, y: float, epsg: int) -> float:
    """
    Score 0..1 de plausibilite (x,y) dans le CRS.
    """
    rng = CRS_RANGES.get(epsg)
    if rng is None and 3942 <= epsg <= 3950:
        rng = CRS_RANGES.get(epsg) or (1_300_000.0, 1_900_000.0, 3_500_000.0, 5_500_000.0)
    if rng is None:
        return 0.5
    xmin, xmax, ymin, ymax = rng
    if xmin <= x <= xmax and ymin <= y <= ymax:
        return 1.0
    # Distance normalisee hors plage
    dx = 0.0 if xmin <= x <= xmax else min(abs(x - xmin), abs(x - xmax)) / max(1.0, xmax - xmin)
    dy = 0.0 if ymin <= y <= ymax else min(abs(y - ymin), abs(y - ymax)) / max(1.0, ymax - ymin)
    return float(max(0.0, 1.0 - (dx + dy)))


def validate_xy_pair(
    x: float,
    y: float,
    epsg: int,
) -> tuple[float, float, bool, float]:
    """
    Verifie (x,y) vs (y,x) pour eviter inversion Easting/Northing.
    Retourne (x_corrige, y_corrige, swapped, score).
    """
    s_ok = score_xy_in_crs(x, y, epsg)
    s_sw = score_xy_in_crs(y, x, epsg)
    if s_sw > s_ok + 0.15:
        return y, x, True, s_sw
    return x, y, False, s_ok


def validate_coordinate_list(
    coords: Iterable[tuple[float, float]],
    epsg: int,
) -> dict:
    """
    Valide une liste de (x,y). Si majorite swappee → recommande swap global.
    """
    pairs = list(coords)
    if not pairs:
        return {
            "epsg": epsg,
            "swap_recommended": False,
            "mean_score": 0.0,
            "mean_score_swapped": 0.0,
            "n": 0,
        }
    scores = [score_xy_in_crs(x, y, epsg) for x, y in pairs]
    scores_sw = [score_xy_in_crs(y, x, epsg) for x, y in pairs]
    mean = sum(scores) / len(scores)
    mean_sw = sum(scores_sw) / len(scores_sw)
    swap = mean_sw > mean + 0.1
    return {
        "epsg": epsg,
        "swap_recommended": swap,
        "mean_score": mean,
        "mean_score_swapped": mean_sw,
        "n": len(pairs),
    }


_TRANSFORMERS: dict[tuple[int, int], Transformer] = {}


def get_transformer(src_epsg: int, dst_epsg: int = 4326) -> Transformer:
    key = (src_epsg, dst_epsg)
    if key not in _TRANSFORMERS:
        _TRANSFORMERS[key] = Transformer.from_crs(
            f"EPSG:{src_epsg}", f"EPSG:{dst_epsg}", always_xy=True
        )
    return _TRANSFORMERS[key]


def to_wgs84(x: float, y: float, epsg: int) -> tuple[float, float]:
    """Convertit (x,y) du CRS source vers lon/lat WGS84."""
    if epsg == 4326:
        # Deja geographique : x=lon, y=lat (apres validation)
        return float(x), float(y)
    tr = get_transformer(epsg, 4326)
    lon, lat = tr.transform(x, y)
    return float(lon), float(lat)


def extract_pdf_text(pdf_path: str | Path, max_pages: int = 3) -> str:
    """Lit le texte des premieres pages + derniere + pages contenant 'EPSG'/'CC'."""
    if fitz is None:
        raise RuntimeError("pymupdf requis pour extract_pdf_text")
    pdf_path = Path(pdf_path)
    doc = fitz.open(pdf_path)
    try:
        parts: list[str] = []
        indices = set(range(min(max_pages, doc.page_count)))
        if doc.page_count > 0:
            indices.add(doc.page_count - 1)
        # Pages intermediaires susceptibles de porter le cartouche / tableau PR
        for i in range(doc.page_count):
            if i in indices:
                continue
            snippet = (doc.load_page(i).get_text("text") or "")[:1200]
            low = snippet.lower()
            if any(
                k in low
                for k in (
                    "epsg",
                    "lambert",
                    "carroyage",
                    "cc45",
                    "cc44",
                    "cc46",
                    "rgf93",
                    "pseudo-mercator",
                    "3945",
                    "2154",
                )
            ):
                indices.add(i)
        for i in sorted(indices):
            parts.append(doc.load_page(i).get_text("text") or "")
        return "\n".join(parts)
    finally:
        doc.close()


def detect_crs_from_pdf(
    pdf_path: str | Path,
    page_text: str | None = None,
    max_pages: int = 4,
) -> CrsDetection:
    text = page_text if page_text is not None else extract_pdf_text(pdf_path, max_pages=max_pages)
    return detect_crs_from_text(text)


def refine_crs_with_samples(
    detection: CrsDetection,
    samples: Iterable[tuple[float, float]],
) -> CrsDetection:
    """
    Ajuste confiance / swap a partir d'echantillons numeriques.
    Peut aussi basculer vers un CRS voisin si scores meilleurs.
    """
    samples = list(samples)
    if not samples:
        return detection

    # Teste le CRS detecte + quelques candidats frequents
    probe = [detection.epsg]
    for alt in (2154, 3857, 4326, 27572, 3945, 3944, 3946):
        if alt not in probe:
            probe.append(alt)

    best_epsg = detection.epsg
    best_score = -1.0
    best_swap = False
    for epsg in probe:
        info = validate_coordinate_list(samples, epsg)
        score = info["mean_score_swapped"] if info["swap_recommended"] else info["mean_score"]
        if score > best_score:
            best_score = score
            best_epsg = epsg
            best_swap = bool(info["swap_recommended"])

    out = CrsDetection(
        epsg=best_epsg,
        name=CRS_NAMES.get(best_epsg, f"EPSG:{best_epsg}"),
        confidence=max(detection.confidence, min(0.99, 0.5 + 0.45 * best_score)),
        method=detection.method
        if best_epsg == detection.epsg
        else f"{detection.method}+sample_refine",
        evidence=list(detection.evidence),
        swapped_xy_suggested=best_swap,
        notes=list(detection.notes),
    )
    if best_epsg != detection.epsg:
        out.notes.append(
            f"CRS ajuste {detection.epsg} -> {best_epsg} via echantillons (score={best_score:.2f})"
        )
    if best_swap:
        out.notes.append("Inversion X/Y recommandee d'apres les plages CRS")
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Detecte le CRS d'un PDF DICT (cartouche).")
    parser.add_argument("pdf", type=Path, nargs="?", default=None)
    parser.add_argument("--text-file", type=Path, default=None, help="Fichier texte a analyser")
    parser.add_argument("--json", action="store_true", help="Sortie JSON")
    args = parser.parse_args(argv)

    if args.text_file is not None:
        text = args.text_file.read_text(encoding="utf-8", errors="replace")
        det = detect_crs_from_text(text)
    elif args.pdf is not None:
        det = detect_crs_from_pdf(args.pdf)
    else:
        print("Usage : py detect_crs.py <pdf> | --text-file f.txt", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(det.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(f"EPSG:{det.epsg}  {det.name}")
        print(f"  confidence={det.confidence:.2f}  method={det.method}")
        if det.evidence:
            print(f"  evidence={det.evidence}")
        if det.notes:
            for n in det.notes:
                print(f"  note: {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
