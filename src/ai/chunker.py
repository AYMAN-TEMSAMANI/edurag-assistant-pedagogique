"""Découpage intelligent (chunking) des supports de cours avec recouvrement."""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.ai.pdf_parser import ExtractedPage


@dataclass
class TextChunk:
    chunk_id: str
    document_id: str
    document_title: str
    course_name: str
    page_number: int
    chunk_index: int
    text: str


def _split_sentences(text: str) -> list[str]:
    """Découpe un texte en paragraphes/phrases tout en préservant la ponctuation."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    units: list[str] = []
    for para in paragraphs:
        sentences = re.split(r"(?<=[.!?;:])\s+", para)
        for sentence in sentences:
            s = sentence.strip()
            if s:
                units.append(s)
    return units


def chunk_pages(
    pages: list[ExtractedPage],
    *,
    document_id: str,
    document_title: str,
    course_name: str,
    chunk_size: int = 700,
    chunk_overlap: int = 120,
) -> list[TextChunk]:
    """Segmente les pages extraites en chunks sémantiques avec recouvrement contrôlé."""
    if chunk_size <= 0:
        raise ValueError("chunk_size doit être strictement positif.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap doit être compris entre 0 et chunk_size - 1.")

    chunks: list[TextChunk] = []
    global_idx = 0

    for page in pages:
        units = _split_sentences(page.text)
        if not units:
            continue

        current_parts: list[str] = []
        current_len = 0

        for unit in units:
            # Si une seule unité dépasse chunk_size, on la découpe par fenêtre glissante
            if len(unit) > chunk_size:
                if current_parts:
                    chunk_text = " ".join(current_parts).strip()
                    chunks.append(
                        TextChunk(
                            chunk_id=f"{document_id}_c{global_idx:04d}",
                            document_id=document_id,
                            document_title=document_title,
                            course_name=course_name,
                            page_number=page.page_number,
                            chunk_index=global_idx,
                            text=chunk_text,
                        )
                    )
                    global_idx += 1
                    current_parts = []
                    current_len = 0

                step = max(1, chunk_size - chunk_overlap)
                for start in range(0, len(unit), step):
                    slice_text = unit[start : start + chunk_size].strip()
                    if slice_text:
                        chunks.append(
                            TextChunk(
                                chunk_id=f"{document_id}_c{global_idx:04d}",
                                document_id=document_id,
                                document_title=document_title,
                                course_name=course_name,
                                page_number=page.page_number,
                                chunk_index=global_idx,
                                text=slice_text,
                            )
                        )
                        global_idx += 1
                continue

            projected_len = current_len + len(unit) + (1 if current_parts else 0)
            if projected_len > chunk_size and current_parts:
                chunk_text = " ".join(current_parts).strip()
                chunks.append(
                    TextChunk(
                        chunk_id=f"{document_id}_c{global_idx:04d}",
                        document_id=document_id,
                        document_title=document_title,
                        course_name=course_name,
                        page_number=page.page_number,
                        chunk_index=global_idx,
                        text=chunk_text,
                    )
                )
                global_idx += 1

                # Recouvrement : conserve la fin du chunk précédent
                overlap_parts: list[str] = []
                overlap_len = 0
                for prev in reversed(current_parts):
                    if overlap_len + len(prev) + 1 <= chunk_overlap:
                        overlap_parts.insert(0, prev)
                        overlap_len += len(prev) + 1
                    else:
                        break
                current_parts = overlap_parts + [unit]
                current_len = sum(len(p) for p in current_parts) + max(0, len(current_parts) - 1)
            else:
                current_parts.append(unit)
                current_len = projected_len

        if current_parts:
            chunk_text = " ".join(current_parts).strip()
            chunks.append(
                TextChunk(
                    chunk_id=f"{document_id}_c{global_idx:04d}",
                    document_id=document_id,
                    document_title=document_title,
                    course_name=course_name,
                    page_number=page.page_number,
                    chunk_index=global_idx,
                    text=chunk_text,
                )
            )
            global_idx += 1

    return chunks
