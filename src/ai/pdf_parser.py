"""Extraction et nettoyage du texte des supports de cours PDF."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass
class ExtractedPage:
    page_number: int
    text: str


class PDFExtractionError(ValueError):
    """Erreur levée lorsqu'un PDF est corrompu ou ne contient aucun texte exploitable."""


def clean_extracted_text(text: str) -> str:
    """Normalise les espaces, sauts de ligne et artefacts courants des PDF."""
    if not text:
        return ""
    text = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    # Supprime les césures en fin de ligne (ex: "archi-\ntecture")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # Réduit les espaces multiples tout en préservant les paragraphes
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def extract_pdf_pages(pdf_path: Path) -> list[ExtractedPage]:
    """Extrait le texte page par page d'un fichier PDF."""
    if not pdf_path.exists():
        raise PDFExtractionError(f"Fichier introuvable : {pdf_path}")

    try:
        reader = PdfReader(str(pdf_path))
    except Exception as exc:
        raise PDFExtractionError(f"Impossible de lire le fichier PDF : {exc}") from exc

    if len(reader.pages) == 0:
        raise PDFExtractionError("Le fichier PDF ne contient aucune page.")

    pages: list[ExtractedPage] = []
    for index, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = clean_extracted_text(raw_text)
        if cleaned:
            pages.append(ExtractedPage(page_number=index, text=cleaned))

    if not pages:
        raise PDFExtractionError(
            "Aucun texte exploitable n'a été extrait du PDF (document probablement scanné sans OCR)."
        )

    return pages
