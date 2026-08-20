#!/usr/bin/env python3
"""
Analyse des reponses GRDF (DICT).

Cas principal couvert :
- Recu sans plan / reseaux non concernes → has_network=false
  (aucune image generee, la chaine continue sans erreur 500).

Usage :
  py scripts/parse_grdf.py data/Reponse_GRDF-....pdf
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pymupdf as fitz

from extract_dict_metadata import extract_metadata_from_pdf

DEFAULT_NO_NETWORK_MESSAGE = "Aucun réseau sur l'emprise des travaux"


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


def read_pdf_text(pdf_path: Path) -> str:
    doc = fitz.open(pdf_path)
    try:
        parts = []
        for i in range(doc.page_count):
            parts.append(doc.load_page(i).get_text("text") or "")
        return "\n".join(parts)
    finally:
        doc.close()


def extract_pieces_jointes_count(page: fitz.Page) -> int | None:
    """
    Lit la valeur a droite de
    'Nombre de pieces jointes, y compris les plans :'
    """
    label_hits = page.search_for("Nombre de pièces jointes") or page.search_for(
        "Nombre de pieces jointes"
    )
    if not label_hits:
        return None

    label = label_hits[0]
    best: tuple[float, int] | None = None
    for b in page.get_text("dict").get("blocks", []):
        if b.get("type") != 0:
            continue
        for line in b.get("lines", []):
            for span in line.get("spans", []):
                txt = (span.get("text") or "").strip()
                if not re.fullmatch(r"\d{1,3}", txt):
                    continue
                x0, y0, x1, y1 = span["bbox"]
                if y1 < label.y0 - 8 or y0 > label.y1 + 8:
                    continue
                if x0 < label.x1 - 5:
                    continue
                dist = x0 - label.x1
                val = int(txt)
                if best is None or dist < best[0]:
                    best = (dist, val)
    return None if best is None else best[1]


# Mentions explicites d'absence de reseau / non concerne
NO_NETWORK_PHRASES = (
    "absence d'ouvrage",
    "absence d ouvrage",
    "absence d'ouvrages",
    "pas de reseau concerne",
    "pas de reseaux concernes",
    "non concerne",
    "non concernes",
    "ne sont pas concernes",
    "n'est pas concerne",
    "n est pas concerne",
    "aucun reseau exploite sur la zone",
    "aucun reseau sur l'emprise",
    "aucun reseau sur lemprise",
    "aucun ouvrage concerne",
    "reseaux/ouvrages que nous exploitons ne sont pas concernes",
    "reseaux ouvrages que nous exploitons ne sont pas concernes",
    "ne sont pas concernes au regard des informations fournies",
    "0 piece jointe",
    "0 pieces jointes",
    "aucune piece jointe",
)


def detect_no_network(pdf_path: Path) -> tuple[bool, dict]:
    """
    True si le recepisse indique absence de plan / reseaux non concernes.
    """
    doc = fitz.open(pdf_path)
    try:
        text = "\n".join(
            (doc.load_page(i).get_text("text") or "") for i in range(doc.page_count)
        )
        norm = _norm(text)
        reasons: list[str] = []

        pieces: int | None = None
        if doc.page_count >= 1:
            pieces = extract_pieces_jointes_count(doc.load_page(0))
        if pieces is None:
            m = re.search(
                r"nombre de pieces jointes[^\n\d]{0,40}(\d{1,3})",
                norm,
            )
            if m:
                pieces = int(m.group(1))

        if pieces == 0:
            reasons.append("nombre_pieces_jointes=0")

        for p in NO_NETWORK_PHRASES:
            if p in norm:
                reasons.append(f"phrase:{p}")

        # Compteur 0 → no_network certain
        if pieces == 0:
            return True, {
                "pieces_jointes": pieces,
                "reasons": reasons or ["pieces_jointes_zero"],
            }

        # Mentions d'absence explicites (hors libelles CERFA toujours presents)
        strong = (
            "absence d'ouvrage",
            "absence d ouvrage",
            "absence d'ouvrages",
            "pas de reseau concerne",
            "pas de reseaux concernes",
            "aucun reseau exploite sur la zone",
            "aucun reseau sur l'emprise",
            "aucun reseau sur lemprise",
            "aucun ouvrage concerne",
            "0 piece jointe",
            "0 pieces jointes",
            "aucune piece jointe",
        )
        if any(p in norm for p in strong):
            return True, {
                "pieces_jointes": pieces,
                "reasons": reasons or ["phrase_forte"],
            }

        # Libelles CERFA "ne sont pas concernes" : uniquement si pieces==0
        # (le texte de la case non cochee est souvent extrait quand meme)
        cerfa_no_net = (
            "reseaux/ouvrages que nous exploitons ne sont pas concernes" in norm
            or "reseaux ouvrages que nous exploitons ne sont pas concernes" in norm
        )
        if cerfa_no_net and pieces == 0:
            return True, {
                "pieces_jointes": pieces,
                "reasons": reasons or ["cerfa_non_concernes+pieces_0"],
            }

        if "non concerne" in norm and pieces == 0:
            return True, {"pieces_jointes": pieces, "reasons": reasons}

        return False, {"pieces_jointes": pieces, "reasons": reasons}
    finally:
        doc.close()


def process_pdf(pdf_path: str | Path, output_dir: str | Path) -> dict:
    """
    Analyse un PDF GRDF.

    Retourne toujours un dict de statut (jamais d'exception pour no_network).
    Ecrit aussi export/grdf_status.json.
    """
    pdf_path = Path(pdf_path).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF introuvable : {pdf_path}")

    no_net, details = detect_no_network(pdf_path)

    try:
        metadata = extract_metadata_from_pdf(str(pdf_path), operator="grdf")
    except Exception as exc:
        print(f"  [warn] metadata GRDF : {exc}", flush=True)
        metadata = {
            "concessionnaire": "GRDF",
            "operator_id": "grdf",
            "type_ouvrage": "Gaz distribution",
            "urgence_tel": None,
            "reference": None,
            "validite": None,
            "classe_precision": None,
            "points_vigilance": [],
        }

    if no_net:
        status = {
            "success": True,
            "has_network": False,
            "concessionnaire": "GRDF",
            "status": "no_network",
            "exploitant": "GRDF",
            "message": DEFAULT_NO_NETWORK_MESSAGE,
            "source": pdf_path.name,
            "source_path": str(pdf_path),
            "details": details,
            "metadata": metadata,
        }
    else:
        status = {
            "success": True,
            "has_network": True,
            "concessionnaire": "GRDF",
            "status": "has_network",
            "exploitant": "GRDF",
            "message": (
                "Des pieces jointes / reseaux semblent presents ; "
                "extraction cartographique GRDF non implementee."
            ),
            "source": pdf_path.name,
            "source_path": str(pdf_path),
            "details": details,
            "metadata": metadata,
        }

    out_json = output_dir / "grdf_status.json"
    out_json.write_text(
        json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    status["status_file"] = str(out_json)
    print(
        f"  Metadata DICT : urgence={metadata.get('urgence_tel')}  "
        f"classe={metadata.get('classe_precision')}  "
        f"ref={metadata.get('reference')}",
        flush=True,
    )
    return status


def main(argv=None) -> int:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Analyse une reponse DICT GRDF.")
    parser.add_argument("pdf", nargs="?", type=Path, default=None)
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=root / "export",
    )
    args = parser.parse_args(argv)

    pdf = args.pdf
    if pdf is None:
        candidates = (
            sorted((root / "data").glob("*GRDF*.pdf")) if (root / "data").is_dir() else []
        )
        pdf = candidates[0] if candidates else None
        if pdf is None:
            print("PDF GRDF introuvable. Passez le chemin en argument.", file=sys.stderr)
            return 1

    pdf = pdf.resolve()
    if not pdf.is_file():
        print(f"Fichier introuvable : {pdf}", file=sys.stderr)
        return 1

    print(f"--- Analyse GRDF : {pdf.name} ---", flush=True)
    try:
        status = process_pdf(pdf, args.output.resolve())
    except Exception as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 1

    print(f"  success    : {status.get('success')}", flush=True)
    print(f"  has_network: {status.get('has_network')}", flush=True)
    print(f"  status     : {status['status']}", flush=True)
    print(f"  concessionnaire : {status.get('concessionnaire')}", flush=True)
    print(f"  message    : {status['message']}", flush=True)
    if status.get("status_file"):
        print(f"  JSON       : {status['status_file']}", flush=True)
    print("--- Termine ---", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
