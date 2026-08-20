#!/usr/bin/env python3
"""
DICT Merger - orchestrateur de la chaine d'extraction / assemblage.

Usage :
  py main.py
  py main.py ./data/mon_chantier/
  py main.py "C:/chemin/vers/dossier_pdf"

Par defaut : <projet>/data (sinon <parent>/data).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pymupdf as fitz

# --- scripts/ sur le PYTHONPATH ---
ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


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
class OperatorHandler:
    """Un exploitant / fournisseur de reponse DICT."""

    id: str
    name: str
    # Mots-cles (deja normalises) : match si AU MOINS un groupe est entierement present
    # Chaque groupe = tuple de sous-chaines toutes requises (AND) ; groupes en OR.
    match_groups: tuple[tuple[str, ...], ...]
    parse: Callable[..., object]
    # Ordre de priorite si plusieurs matchent (plus bas = prioritaire)
    priority: int = 100

    def matches(self, page_text: str) -> bool:
        t = _norm(page_text)
        for group in self.match_groups:
            if all(token in t for token in group):
                return True
        return False


def _parse_enedis(pdf: Path, export_dir: Path) -> Path:
    from parse_enedis import process_pdf

    return process_pdf(pdf, export_dir, dpi=300)


def _parse_eau_bordeaux(pdf: Path, export_dir: Path) -> Path:
    from parse_eau_bordeaux import process_pdf

    png, _meta = process_pdf(pdf, export_dir, dpi=150)
    return Path(png)


def _parse_orange(pdf: Path, export_dir: Path) -> Path:
    from parse_orange import process_pdf

    png, _meta = process_pdf(pdf, export_dir, dpi=300)
    return Path(png)


def _parse_sdeeg(pdf: Path, export_dir: Path) -> Path:
    from parse_sdeeg import process_pdf

    png, _meta = process_pdf(pdf, export_dir, dpi=300)
    return Path(png)


def _parse_grdf(pdf: Path, export_dir: Path) -> dict:
    from parse_grdf import process_pdf

    return process_pdf(pdf, export_dir)


# Registre extensible : ajouter un OperatorHandler ici pour un nouvel exploitant.
OPERATORS: list[OperatorHandler] = [
    OperatorHandler(
        id="enedis",
        name="Enedis",
        match_groups=(
            ("enedis",),
            ("electricite",),
            ("electricite de france",),
            ("draqn",),
        ),
        parse=_parse_enedis,
        priority=10,
    ),
    OperatorHandler(
        id="eau_bordeaux",
        name="Regie Eau Bordeaux Metropole",
        match_groups=(
            ("regie eau",),
            ("bordeaux metropole",),
            ("regie de l'eau",),
            ("eau bordeaux",),
        ),
        parse=_parse_eau_bordeaux,
        priority=20,
    ),
    OperatorHandler(
        id="orange",
        name="Orange",
        match_groups=(
            ("orange",),
            ("pole rdt",),
            ("rdict",),
        ),
        parse=_parse_orange,
        priority=30,
    ),
    OperatorHandler(
        id="grdf",
        name="GRDF",
        match_groups=(
            ("grdf",),
            ("gaz reseau distribution france",),
        ),
        parse=_parse_grdf,
        priority=40,
    ),
    OperatorHandler(
        id="sdeeg",
        name="SDEEG - Eclairage Public",
        match_groups=(
            ("sdeeg",),
            ("eclairage public",),
            ("sdeeg-33",),
            ("sdeeg 33",),
        ),
        parse=_parse_sdeeg,
        # Avant Enedis : le formulaire DICT peut contenir "electricite"
        priority=5,
    ),
]


@dataclass
class DetectedPdf:
    path: Path
    operator: OperatorHandler | None
    page1_preview: str = ""


@dataclass
class RunReport:
    input_dir: Path
    export_dir: Path
    pdfs: list[DetectedPdf] = field(default_factory=list)
    parsed: list[tuple[str, Path]] = field(default_factory=list)
    skipped: list[tuple[Path, str]] = field(default_factory=list)
    errors: list[tuple[Path, str]] = field(default_factory=list)
    # Infos non bloquantes (ex: GRDF no_network)
    infos: list[dict] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)
    final_png: Path | None = None
    final_files: dict[str, Path] = field(default_factory=dict)
    elapsed_s: float = 0.0


def default_input_dir() -> Path:
    """<projet>/data si present, sinon <parent>/data."""
    candidates = [ROOT / "data", ROOT.parent / "data"]
    for c in candidates:
        if c.is_dir():
            return c
    return candidates[0]


def list_pdfs(folder: Path) -> list[Path]:
    found: dict[str, Path] = {}
    for p in folder.iterdir():
        if p.is_file() and p.suffix.lower() == ".pdf":
            found[p.name.lower()] = p
    return sorted(found.values(), key=lambda x: x.name.lower())


def read_first_page_text(pdf_path: Path, max_chars: int = 8000) -> str:
    doc = fitz.open(pdf_path)
    try:
        if doc.page_count < 1:
            return ""
        text = doc.load_page(0).get_text("text") or ""
        # Fallback leger : page 1 parfois quasi vide -> page 2
        if len(text.strip()) < 40 and doc.page_count >= 2:
            text = (text + "\n" + (doc.load_page(1).get_text("text") or "")).strip()
        return text[:max_chars]
    finally:
        doc.close()


def detect_operator(page_text: str) -> OperatorHandler | None:
    hits = [op for op in OPERATORS if op.matches(page_text)]
    if not hits:
        return None
    hits.sort(key=lambda op: op.priority)
    return hits[0]


def detect_pdfs(folder: Path) -> list[DetectedPdf]:
    out: list[DetectedPdf] = []
    seen: set[Path] = set()
    for pdf in list_pdfs(folder):
        key = pdf.resolve()
        if key in seen:
            continue
        seen.add(key)
        try:
            text = read_first_page_text(pdf)
        except Exception as exc:
            out.append(DetectedPdf(path=pdf, operator=None, page1_preview=f"[erreur lecture: {exc}]"))
            continue
        # Inclut le nom de fichier (ex: Reponse_ORANGE-...) pour les cas
        # ou la page 1 est un formulaire generique sans marque.
        haystack = f"{text}\n{pdf.stem}"
        op = detect_operator(haystack)
        out.append(DetectedPdf(path=pdf, operator=op, page1_preview=text[:200]))
    return out


def run_assemblies(export_dir: Path, report: RunReport) -> None:
    from assemble_dict_plans import main as assemble_enedis_main
    from assemble_multi import main as assemble_multi_main

    has_enedis_tiles = any(export_dir.glob("plan_page_*.json"))
    has_eau = (export_dir / "eau_plan.png").is_file() and (
        export_dir / "eau_plan.json"
    ).is_file()
    has_orange = (export_dir / "orange_plan.png").is_file() and (
        export_dir / "orange_plan.json"
    ).is_file()
    has_sdeeg = (export_dir / "sdeeg_plan.png").is_file() and (
        export_dir / "sdeeg_plan.json"
    ).is_file()

    if has_enedis_tiles:
        print("\n=== Assemblage Enedis (fond de reference) ===", flush=True)
        rc = assemble_enedis_main(["-i", str(export_dir), "-o", str(export_dir)])
        if rc != 0:
            raise RuntimeError(f"assemble_dict_plans a echoue (code {rc})")
        report.steps.append("assemble_dict_plans")

        # Recalage LoFTR securise → BBox officielle Enedis (si seuils OK)
        print("\n=== Recalage LoFTR Enedis (seuils securite) ===", flush=True)
        try:
            from ai_matcher import refine_enedis_assemble_bbox

            loftr = refine_enedis_assemble_bbox(export_dir)
            if loftr.ok:
                print(
                    f"  OK LoFTR : dE={loftr.dx_m:+.2f} m  dN={loftr.dy_m:+.2f} m  "
                    f"inliers={loftr.n_inliers}  rmse={loftr.ransac_rmse_px:.2f}px  "
                    f"rot={loftr.dtheta_deg:+.2f}° → BBox officielle mise a jour",
                    flush=True,
                )
                report.steps.append("loftr_enedis:ok")
            else:
                print(
                    f"  REJET LoFTR (BBox V1 conservee) : "
                    f"inliers={loftr.n_inliers} rot={loftr.dtheta_deg:+.2f}° "
                    f"rmse={loftr.ransac_rmse_px:.2f}px",
                    flush=True,
                )
                for n in loftr.notes[-3:]:
                    print(f"    · {n}", flush=True)
                report.steps.append("loftr_enedis:reject")
        except Exception as exc:
            print(f"  [warn] LoFTR Enedis ignore : {exc}", flush=True)
            report.steps.append(f"loftr_enedis:error")
    else:
        print("\n[skip] Aucune dalle Enedis -> assemblage fond ignore", flush=True)

    enedis_png = export_dir / "plan_de_synthese_assemble.png"
    has_secondary = has_eau or has_orange or has_sdeeg
    if has_secondary and enedis_png.is_file():
        print("\n=== Superposition multi-reseaux ===", flush=True)
        rc = assemble_multi_main(["-i", str(export_dir), "-o", str(export_dir)])
        if rc != 0:
            raise RuntimeError(f"assemble_multi a echoue (code {rc})")
        report.steps.append("assemble_multi")
    elif has_secondary and not enedis_png.is_file():
        print(
            "\n[skip] Calques secondaires presents mais pas de fond Enedis -> multi ignore",
            flush=True,
        )
        print(
            "  → Les calques natifs (orange_plan / sdeeg_plan / eau_plan) "
            "restent disponibles pour l'API / carte.",
            flush=True,
        )
        for name in ("orange_plan.png", "sdeeg_plan.png", "eau_plan.png"):
            p = export_dir / name
            if p.is_file():
                print(f"  ✓ {name} + {p.with_suffix('.json').name}", flush=True)
    else:
        print("\n[skip] Pas de calque Eau/Orange/SDEEG -> multi ignore", flush=True)


def publish_final(export_dir: Path) -> tuple[Path | None, dict[str, Path]]:
    """
    Publie PLAN_SYNTHESE_FINAL.png (+ GeoTIFF, worldfile, KML).
    Retourne (png_path, fichiers_generes).

    Accepte aussi un calque autonome (Orange / SDEEG / Eau) si pas d'assemblage
    Enedis — cas import d'un seul PDF concessionnaire.
    """
    candidates = [
        export_dir / "plan_de_synthese_MULTI_RESEAUX.png",
        export_dir / "plan_de_synthese_assemble.png",
        export_dir / "orange_plan.png",
        export_dir / "sdeeg_plan.png",
        export_dir / "eau_plan.png",
    ]
    src = next((p for p in candidates if p.is_file()), None)
    if src is None:
        print("  [publish] aucun PNG candidat pour PLAN_SYNTHESE_FINAL", flush=True)
        return None, {}

    print(f"  [publish] source finale : {src.name}", flush=True)
    dst = export_dir / "PLAN_SYNTHESE_FINAL.png"
    shutil.copy2(src, dst)
    src_json = src.with_suffix(".json")
    meta = None
    if src_json.is_file():
        shutil.copy2(src_json, export_dir / "PLAN_SYNTHESE_FINAL.json")
        with open(src_json, encoding="utf-8") as f:
            meta = json.load(f)

    files: dict[str, Path] = {"png": dst}
    if (export_dir / "PLAN_SYNTHESE_FINAL.json").is_file():
        files["json"] = export_dir / "PLAN_SYNTHESE_FINAL.json"

    print("\n=== Export georeference PLAN_SYNTHESE_FINAL ===", flush=True)
    try:
        from export_georef import export_georeferenced_plan, print_export_summary

        geo = export_georeferenced_plan(
            dst,
            meta,
            out_stem="PLAN_SYNTHESE_FINAL",
        )
        print_export_summary(geo)
        for kind, path in geo.get("files", {}).items():
            files[kind] = Path(path)
    except Exception as exc:
        print(f"  [warn] Export georef FINAL echoue : {exc}", flush=True)

    return dst, files


def run_pipeline(input_dir: Path, export_dir: Path) -> RunReport:
    t0 = time.perf_counter()
    report = RunReport(input_dir=input_dir, export_dir=export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)

    print(f"Dossier source : {input_dir}", flush=True)
    print(f"Dossier export : {export_dir}", flush=True)

    detected = detect_pdfs(input_dir)
    report.pdfs = detected
    print(f"\nPDF trouves : {len(detected)}", flush=True)

    if not detected:
        print("Aucun fichier .pdf dans le dossier.", flush=True)
        report.elapsed_s = time.perf_counter() - t0
        return report

    # --- 1. Parsers ---
    print("\n=== Detection / extraction ===", flush=True)
    for item in detected:
        if item.operator is None:
            msg = "exploitant non reconnu"
            print(f"  ? {item.path.name} - {msg}", flush=True)
            report.skipped.append((item.path, msg))
            continue
        print(
            f"  -> {item.path.name}  [{item.operator.name} / {item.operator.id}]",
            flush=True,
        )
        # Apercu CRS cartouche (Point 2)
        try:
            from detect_crs import detect_crs_from_text

            preview = item.page1_preview or ""
            crs = detect_crs_from_text(f"{preview}\n{item.path.stem}")
            if crs.confidence >= 0.4:
                print(
                    f"     CRS probable : EPSG:{crs.epsg} "
                    f"({crs.name}, {crs.confidence:.2f})",
                    flush=True,
                )
        except Exception:
            pass
        try:
            out = item.operator.parse(item.path, export_dir)
            # Statut structure (ex: GRDF no_network) : info, ne bloque pas
            if isinstance(out, dict) and out.get("status"):
                status = str(out.get("status"))
                message = str(out.get("message") or status)
                exploitant = str(
                    out.get("concessionnaire")
                    or out.get("exploitant")
                    or item.operator.name
                )
                has_network = out.get("has_network")
                if has_network is None:
                    has_network = status != "no_network"
                info = {
                    "success": bool(out.get("success", True)),
                    "file": item.path.name,
                    "operator_id": item.operator.id,
                    "concessionnaire": exploitant,
                    "exploitant": exploitant,
                    "status": status,
                    "has_network": bool(has_network),
                    "message": message,
                    "metadata": out.get("metadata"),
                }
                report.infos.append(info)
                report.steps.append(f"info:{item.operator.id}:{status}")
                if status == "no_network" or has_network is False:
                    print(
                        f"    INFO [{exploitant}] {message} "
                        f"(pas de calque genere)",
                        flush=True,
                    )
                else:
                    print(
                        f"    INFO [{exploitant}] {message}",
                        flush=True,
                    )
                continue

            report.parsed.append((item.operator.id, item.path))
            report.steps.append(f"parse:{item.operator.id}:{item.path.name}")
            print(f"    OK -> {out}", flush=True)
        except Exception as exc:
            print(f"    ERREUR : {exc}", flush=True)
            report.errors.append((item.path, str(exc)))

    # --- 2-3. Assemblages ---
    if report.parsed:
        try:
            run_assemblies(export_dir, report)
        except Exception as exc:
            print(f"\nERREUR assemblage : {exc}", file=sys.stderr)
            report.errors.append((export_dir, str(exc)))

    # --- 4. Sortie finale georeferencee ---
    report.final_png, report.final_files = publish_final(export_dir)
    if report.final_files:
        report.steps.append("export_georef")
    report.elapsed_s = time.perf_counter() - t0

    # Rapport machine-lisible pour l'API / UI (notices sans reseau, etc.)
    notices = [
        {
            "success": bool(info.get("success", True)),
            "concessionnaire": info.get("concessionnaire") or info.get("exploitant"),
            "operator_id": info.get("operator_id"),
            "has_network": bool(info.get("has_network", True)),
            "message": info.get("message"),
            "file": info.get("file"),
            "status": info.get("status"),
            "metadata": info.get("metadata"),
        }
        for info in report.infos
    ]
    pipeline_status = {
        "success": len(report.errors) == 0
        or bool(report.parsed)
        or bool(report.infos),
        "parsed_count": len(report.parsed),
        "error_count": len(report.errors),
        "info_count": len(report.infos),
        "notices": notices,
        "no_network": [n for n in notices if not n.get("has_network")],
        "errors": [
            {"file": str(p), "message": msg} for p, msg in report.errors
        ],
        "elapsed_s": report.elapsed_s,
    }
    try:
        (export_dir / "pipeline_status.json").write_text(
            json.dumps(pipeline_status, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception as exc:
        print(f"  [warn] pipeline_status.json : {exc}", flush=True)

    # Fiches securite consolidees (urgence / classe / refs)
    try:
        sheets = _collect_safety_sheets(export_dir)
        (export_dir / "safety_sheets.json").write_text(
            json.dumps({"sheets": sheets}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        if sheets:
            print(f"  Fiches securite : {len(sheets)} concessionnaire(s)", flush=True)
    except Exception as exc:
        print(f"  [warn] safety_sheets.json : {exc}", flush=True)

    return report


def _collect_safety_sheets(export_dir: Path) -> list[dict]:
    """Agrege metadata depuis les JSON d'export des parsers."""
    candidates = [
        ("enedis", "enedis_metadata.json"),
        ("orange", "orange_plan.json"),
        ("sdeeg", "sdeeg_plan.json"),
        ("eau_bordeaux", "eau_plan.json"),
        ("grdf", "grdf_status.json"),
    ]
    sheets: list[dict] = []
    seen: set[str] = set()
    for op_id, name in candidates:
        path = export_dir / name
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        meta = data.get("metadata") if isinstance(data, dict) else None
        if not isinstance(meta, dict):
            continue
        key = str(meta.get("operator_id") or op_id).lower()
        if key in seen:
            continue
        seen.add(key)
        sheets.append(meta)
    return sheets


def print_summary(report: RunReport) -> None:
    ops = sorted({op_id for op_id, _ in report.parsed})
    print("\n" + "=" * 60, flush=True)
    print(" RECAPITULATIF", flush=True)
    print("=" * 60, flush=True)
    print(f"  Source          : {report.input_dir}", flush=True)
    print(f"  Export          : {report.export_dir}", flush=True)
    print(f"  PDF trouves     : {len(report.pdfs)}", flush=True)
    print(f"  Parsers OK      : {len(report.parsed)}", flush=True)
    print(f"  Exploitants     : {', '.join(ops) if ops else '(aucun)'}", flush=True)
    print(f"  Infos           : {len(report.infos)}", flush=True)
    print(f"  Ignores         : {len(report.skipped)}", flush=True)
    print(f"  Erreurs         : {len(report.errors)}", flush=True)
    if report.infos:
        print("  Details infos   :", flush=True)
        for info in report.infos:
            print(
                f"    - {info.get('exploitant')} [{info.get('status')}] "
                f"{info.get('file')}: {info.get('message')}",
                flush=True,
            )
    print(
        f"  Etapes          : {', '.join(report.steps) if report.steps else '(aucune)'}",
        flush=True,
    )
    if report.final_png:
        print(f"  Plan final PNG  : {report.final_png}", flush=True)
    else:
        print("  Plan final PNG  : (non genere)", flush=True)
    if report.final_files:
        print("  Fichiers generes :", flush=True)
        for kind in ("png", "json", "tif", "tfw", "pgw", "kml", "kmz"):
            path = report.final_files.get(kind)
            if path:
                print(f"    - {kind:4s} : {path}", flush=True)
    print(f"  Temps execution : {report.elapsed_s:.1f} s", flush=True)
    print("=" * 60 + "\n", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Chaine DICT : detection PDF -> extraction -> assemblage -> synthese."
    )
    parser.add_argument(
        "dossier",
        nargs="?",
        type=Path,
        default=None,
        help="Dossier contenant les PDF DICT (defaut: ./data ou ../data)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=ROOT / "export",
        help="Dossier d'export (defaut: ./export)",
    )
    parser.add_argument(
        "--list-only",
        action="store_true",
        help="Detecte les PDF/exploitants sans lancer les parsers",
    )
    args = parser.parse_args(argv)

    input_dir = (args.dossier or default_input_dir()).resolve()
    export_dir = args.output.resolve()

    if not input_dir.is_dir():
        print(f"Dossier introuvable : {input_dir}", file=sys.stderr)
        print(
            "Creez-le ou passez un chemin : py main.py ./data/mon_chantier/",
            file=sys.stderr,
        )
        return 1

    if args.list_only:
        detected = detect_pdfs(input_dir)
        print(f"PDF dans {input_dir} :", flush=True)
        for d in detected:
            label = d.operator.name if d.operator else "INCONNU"
            print(f"  - {d.path.name}  ->  {label}", flush=True)
        return 0

    print("--- DICT Merger - pipeline automatique ---", flush=True)
    report = run_pipeline(input_dir, export_dir)
    print_summary(report)

    if report.errors and not report.final_png:
        return 1
    # Succes partiel : infos (ex. GRDF no_network) ne sont pas des echecs
    if not report.parsed and not report.final_png and not report.infos:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
