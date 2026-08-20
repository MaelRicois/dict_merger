#!/usr/bin/env python3
"""
Extraction des metadonnees reglementaires DICT (urgence, reference, classe, vigilances).

Usage :
  from extract_dict_metadata import extract_dict_metadata, read_pdf_text
  meta = extract_dict_metadata(text, operator=\"enedis\", source_name=pdf.name)
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Any

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz  # type: ignore


OPERATOR_LABELS = {
    "enedis": ("Enedis", "Electricite / BT-HTA"),
    "grdf": ("GRDF", "Gaz distribution"),
    "orange": ("Orange", "Telecommunications / fibre"),
    "eau_bordeaux": ("Regie Eau Bordeaux Metropole", "Eau potable"),
    "sdeeg": ("SDEEG", "Eclairage public"),
}

# Numeros d'urgence nationaux / regionaux connus (fallback si OCR vide)
OPERATOR_URGENCY_FALLBACKS = {
    "enedis": "09 70 83 19 70",
    "grdf": "0 800 00 01 12",
    "orange": "0 800 00 33 37",
    "eau_bordeaux": "09 77 40 10 13",
    "sdeeg": None,
}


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
    return t


def read_pdf_text(pdf_path: str, max_pages: int | None = None) -> str:
    doc = fitz.open(pdf_path)
    try:
        n = doc.page_count if max_pages is None else min(doc.page_count, max_pages)
        parts = [(doc.load_page(i).get_text("text") or "") for i in range(n)]
        return "\n".join(parts)
    finally:
        doc.close()


def _clean_phone(raw: str) -> str | None:
    digits = re.sub(r"\D", "", raw)
    if digits.startswith("33") and len(digits) >= 11:
        digits = "0" + digits[2:]
    if len(digits) == 10 and digits[0] == "0":
        # Filtre OCR pourri (ex. 02103869 issus de refs)
        if digits.startswith("0210") or digits.startswith("0260"):
            return None
        if digits.count(digits[2]) >= 6:  # 0888888888-like
            return None
        grouped = " ".join(digits[i : i + 2] for i in range(0, 10, 2))
        return grouped
    return None


def _phones_in_text(text: str) -> list[str]:
    patterns = [
        r"\+33\s*[1-9](?:[\s.\-]?\d{2}){4}",
        r"0\s*[1-9](?:[\s.\-]?\d{2}){4}",
        r"0\s*800(?:[\s.\-]?\d{2}){3}",
        r"0\s*810(?:[\s.\-]?\d{2}){3}",
        r"0\s*977(?:[\s.\-]?\d{2}){3}",
    ]
    found: list[str] = []
    seen: set[str] = set()
    for pat in patterns:
        for m in re.finditer(pat, text):
            cleaned = _clean_phone(m.group(0))
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                found.append(cleaned)
    return found


def _extract_urgence_tel(text: str, operator: str) -> str | None:
    norm = _norm(text)
    # Fenetres autour des mots cles urgence / degradation / astreinte
    windows: list[str] = []
    for m in re.finditer(
        r".{0,60}(?:urgence|astreinte|degradation|endommagement|"
        r"numero de telephone suivant|contactez nos services|"
        r"en cas de).{0,120}",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    ):
        windows.append(m.group(0))
    for w in windows:
        phones = _phones_in_text(w)
        if phones:
            # Preferer 08xx / 09xx / 0 800
            for p in phones:
                d = re.sub(r"\D", "", p)
                if d.startswith("08") or d.startswith("09") or d.startswith("0800"):
                    return p
            return phones[0]

    # Fallback : premier telephone plausible du document (hors 01/02 parasites)
    all_phones = _phones_in_text(text)
    for p in all_phones:
        d = re.sub(r"\D", "", p)
        if d.startswith(("08", "09", "06", "07")):
            return p
    # Numero connu exploitant
    fb = OPERATOR_URGENCY_FALLBACKS.get(operator)
    if fb:
        return fb
    return all_phones[0] if all_phones else None


def _extract_reference(text: str, source_name: str | None) -> str | None:
    patterns = [
        r"N[°o]\s*consultation\s+du\s+t[eé]l[eé]service\s*[:\s]*([A-Z0-9.\-/]{6,})",
        r"R[eé]f[eé]rence\s+de\s+l['’]?exploitant\s*[:\s]*([A-Z0-9.\-/]{6,})",
        r"R[eé]f[eé]rence\s+(?:dossier|affaire)\s*[:\s]*([A-Z0-9.\-/]{6,})",
        r"(20\d{2}\d{7,8}D)",
        r"(\d{10}\.\d{6}RDC\d{2})",
    ]
    for pat in patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            ref = m.group(1).strip().strip("_").strip()
            if len(ref) >= 6 and not set(ref) <= set("_-."):
                return ref
    # Depuis le nom de fichier
    if source_name:
        m = re.search(r"(20\d{2}\d{7,8}D)", source_name)
        if m:
            return m.group(1)
        m = re.search(r"_(\d{8,12})\.pdf$", source_name, flags=re.IGNORECASE)
        if m:
            return m.group(1)
    return None


def _extract_date(text: str) -> str | None:
    patterns = [
        r"Date\s+de\s+(?:r[eé]ception|r[eé]ponse|emission)\s*[:\s]*(\d{1,2}[/.\-]\d{1,2}[/.\-]\d{2,4})",
        r"(\d{1,2}[/.\-]\d{1,2}[/.\-]20\d{2})",
    ]
    for pat in patterns:
        for m in re.finditer(pat, text, flags=re.IGNORECASE):
            return m.group(1).replace("-", "/").replace(".", "/")
    return None


def _parse_fr_date(s: str) -> datetime | None:
    for fmt in ("%d/%m/%Y", "%d/%m/%y"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def _extract_validite(text: str, date_reponse: str | None) -> str | None:
    norm = _norm(text)
    m = re.search(
        r"duree de validite[^\n.]{0,40}?(\d+\s*mois)",
        norm,
    )
    if m:
        months = re.search(r"(\d+)", m.group(1))
        base = f"Validite {months.group(1)} mois" if months else m.group(1)
        if date_reponse:
            dt = _parse_fr_date(date_reponse)
            if dt and months:
                end = dt + timedelta(days=30 * int(months.group(1)))
                return f"{base} (jusqu'au {end.strftime('%d/%m/%Y')})"
        return base
    if "trois mois" in norm and "validite" in norm:
        if date_reponse:
            dt = _parse_fr_date(date_reponse)
            if dt:
                end = dt + timedelta(days=90)
                return f"Validite 3 mois (jusqu'au {end.strftime('%d/%m/%Y')})"
        return "Validite 3 mois"
    if date_reponse:
        dt = _parse_fr_date(date_reponse)
        if dt:
            end = dt + timedelta(days=90)
            return f"Reponse du {date_reponse} — validite usuelle 3 mois (jusqu'au {end.strftime('%d/%m/%Y')})"
    return None


def _extract_classe_precision(text: str) -> str | None:
    # Preferer declarations explicites sur le plan / cartouche
    patterns = [
        r"classe\s+de\s+pr[eé]cision\s*[:\s]*([ABC])\b",
        r"pr[eé]cision\s*[:\s]*classe\s*([ABC])\b",
        r"\bclasse\s*([ABC])\b(?:\s*[,;)]|\s|$)",
    ]
    classes: list[str] = []
    for pat in patterns:
        for m in re.finditer(pat, text, flags=re.IGNORECASE):
            c = m.group(1).upper()
            if c not in classes:
                classes.append(c)
    # Mentions type "classe A, B ou C" generiques → ignorer si seul hit
    if re.search(r"classe\s+de\s+pr[eé]cision\s+A,\s*B\s+ou\s+C", text, re.I):
        # Ne garder que si une classe est aussi citee a part
        specific = re.findall(
            r"cartographi[eé]s?\s+en\s+classe\s+([ABC])|"
            r"ouvrages?\s+en\s+classe\s+([ABC])|"
            r"classe\s+de\s+pr[eé]cision\s+([ABC])\b(?!\s*,\s*B)",
            text,
            flags=re.IGNORECASE,
        )
        flat = [g for t in specific for g in t if g]
        if flat:
            return "/".join(dict.fromkeys(x.upper() for x in flat))
        if "voir plan" in _norm(text):
            return "Voir plan"
        return None
    if classes:
        return "/".join(classes)
    if re.search(r"classe\s+de\s+pr[eé]cision\s*:\s*voir\s+plan", text, re.I):
        return "Voir plan"
    return None


def _extract_points_vigilance(text: str, operator: str) -> list[str]:
    norm = _norm(text)
    points: list[str] = []

    checks: list[tuple[str, str | tuple[str, ...]]] = [
        ("Presence HTA / haute tension", ("hta", "haute tension", "htb")),
        ("Gaz moyenne pression / MPB", ("mpb", "moyenne pression", "gaz mp")),
        ("Fibre / reseau sensible", ("fibre sensible", "reseau sensible", "cables optiques")),
        ("Servitude protegeant l'ouvrage", ("servitude protegeant", "servitude")),
        ("Branchements non cartographies", ("branchements non cartograph", "sans affleurant")),
        ("Investigations complementaires", ("investigations complementaires",)),
        ("Pose sans tranchee — vigilance", ("sans tranchee", "forage dirige")),
        ("Ouvrage sensible", ("sensible :", "ouvrage sensible")),
    ]
    for label, keys in checks:
        if isinstance(keys, str):
            keys = (keys,)
        if any(k in norm for k in keys):
            if label not in points:
                points.append(label)

    # Specifiques operateurs
    if operator == "enedis" and ("bt" in norm or "hta" in norm):
        if "Reseau electrique Enedis" not in points:
            points.insert(0, "Reseau electrique Enedis (BT/HTA)")
    if operator == "grdf" and "gaz" in norm:
        if "Reseau gaz GRDF" not in points:
            points.insert(0, "Reseau gaz GRDF")
    if operator == "orange" and ("fibre" in norm or "telecom" in norm or "orange" in norm):
        if "Reseau telecom Orange" not in points:
            points.insert(0, "Reseau telecom Orange")
    if operator == "sdeeg" and ("eclairage" in norm or "sdeeg" in norm):
        if "Eclairage public SDEEG" not in points:
            points.insert(0, "Eclairage public SDEEG")
    if operator == "eau_bordeaux" and "eau" in norm:
        if "Reseau eau potable" not in points:
            points.insert(0, "Reseau eau potable")

    return points[:8]


def extract_dict_metadata(
    text: str,
    operator: str,
    source_name: str | None = None,
) -> dict[str, Any]:
    """
    Retourne un objet metadata structure pour l'UI Fiche Securite.
    """
    op = (operator or "").strip().lower()
    if op in ("regie-eau-bordeaux-metropole", "regie_eau", "eau"):
        op = "eau_bordeaux"
    label, ouvrage = OPERATOR_LABELS.get(op, (operator.upper() if operator else "?", "Ouvrage"))

    date_reponse = _extract_date(text)
    urgence = _extract_urgence_tel(text, op)
    reference = _extract_reference(text, source_name)
    validite = _extract_validite(text, date_reponse)
    classe = _extract_classe_precision(text)
    vigilance = _extract_points_vigilance(text, op)

    return {
        "concessionnaire": label,
        "operator_id": op,
        "type_ouvrage": ouvrage,
        "urgence_tel": urgence,
        "reference": reference,
        "date_reponse": date_reponse,
        "validite": validite,
        "classe_precision": classe,
        "points_vigilance": vigilance,
    }


def extract_metadata_from_pdf(
    pdf_path: str,
    operator: str,
    max_pages: int | None = 6,
) -> dict[str, Any]:
    from pathlib import Path

    path = Path(pdf_path)
    text = read_pdf_text(str(path), max_pages=max_pages)
    # Pour Enedis (souvent long), relire aussi les 2 dernieres pages (cartouche)
    try:
        doc = fitz.open(path)
        if doc.page_count > 6:
            extra = "\n".join(
                (doc.load_page(i).get_text("text") or "")
                for i in range(max(0, doc.page_count - 2), doc.page_count)
            )
            text = text + "\n" + extra
        doc.close()
    except Exception:
        pass
    return extract_dict_metadata(text, operator=operator, source_name=path.name)
