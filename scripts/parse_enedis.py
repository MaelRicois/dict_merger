#!/usr/bin/env python3
"""
Extraction Enedis / DICT electricite.

Facade propre autour de extract_dict_plans.traiter_pdf_dict,
pour un dispatch uniforme depuis main.py.
Ecrit aussi enedis_metadata.json (fiche securite DICT).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from extract_dict_metadata import extract_metadata_from_pdf
from extract_dict_plans import traiter_pdf_dict


def process_pdf(
    pdf_path: str | Path,
    output_dir: str | Path,
    dpi: int = 300,
) -> Path:
    """
    Extrait les dalles de plan Enedis vers output_dir (plan_page_*.png/json).
    Retourne le dossier de sortie.
    """
    pdf_path = Path(pdf_path).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF introuvable : {pdf_path}")
    traiter_pdf_dict(str(pdf_path), output_dir=str(output_dir), dpi=dpi)

    try:
        metadata = extract_metadata_from_pdf(str(pdf_path), operator="enedis")
        payload = {
            "source": pdf_path.name,
            "source_path": str(pdf_path),
            "operator": "ENEDIS",
            "operator_id": "enedis",
            "metadata": metadata,
        }
        out = output_dir / "enedis_metadata.json"
        out.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            f"  Metadata DICT : urgence={metadata.get('urgence_tel')}  "
            f"classe={metadata.get('classe_precision')}  "
            f"ref={metadata.get('reference')}",
            flush=True,
        )
    except Exception as exc:
        print(f"  [warn] metadata Enedis : {exc}", flush=True)

    return output_dir


def main(argv=None) -> int:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Extrait les dalles Enedis / DICT.")
    parser.add_argument("pdf", type=Path, help="Chemin du PDF Enedis")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=root / "export",
        help="Dossier de sortie (defaut: export/)",
    )
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args(argv)

    pdf = args.pdf.resolve()
    if not pdf.is_file():
        print(f"Fichier introuvable : {pdf}", file=sys.stderr)
        return 1

    print(f"--- Extraction Enedis : {pdf.name} ---", flush=True)
    try:
        out = process_pdf(pdf, args.output, dpi=args.dpi)
    except Exception as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 1
    print(f"--- Termine → {out} ---", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
