"""Extraction multimodale universelle (pypdf + Gemini Vision OCR) pour tout type de PDF."""

from __future__ import annotations

import base64
import io
import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import requests
from pypdf import PdfReader

logger = logging.getLogger(__name__)


@dataclass
class ExtractedPage:
    page_number: int
    text: str
    ocr_used: bool = False


class PDFExtractionError(ValueError):
    """Erreur levée lorsqu'un PDF est corrompu ou ne contient aucun texte exploitable."""


_TOC_DOT_LEADER_RE = re.compile(r"(?:\.{4,}|(?:\.\s+){3,}|\.{2,}\s*\d+\s*$)")
_STANDALONE_PAGE_NUM_RE = re.compile(
    r"^(?:page\s*)?(?:\d{1,4}(?:\s*/\s*\d{1,4})?|[ivxlcdm]{1,6})$", re.IGNORECASE
)
_DECORATIVE_LINE_RE = re.compile(r"^[\s._\-=•·*]{3,}$")

_VISION_OCR_PROMPT = (
    "You are a precision academic OCR & slide transcription engine.\n"
    "Faithfully transcribe ALL visible content on this PDF page/slide in its EXACT original language (French or English).\n"
    "Strict rules:\n"
    "1. Transcribe every title, heading, bullet point, label, code snippet, and body text faithfully.\n"
    "2. Reproduce every table accurately as a clean Markdown table (`| col1 | col2 |`).\n"
    "3. Transcribe EVERY mathematical formula, equation, fraction, sum, log, matrix, Greek letter, hat/bar, and subscript in exact LaTeX "
    "(`$$ ... $$` for display equations on their own line, `$ ... $` for inline symbols and expressions).\n"
    "4. If the page contains a chart, curve, plot, or diagram, add ONE concise sentence describing what it illustrates, "
    "prefixed with `[Schéma/Graphique]` (or `[Chart/Diagram]` in English).\n"
    "5. NEVER invent content not visibly present on this page. If the page is purely blank or decorative, return an empty string."
)

_VISION_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-2.5-flash",
)

# Cache du premier modèle Vision validé pour éviter les allers-retours 404 répétés sur chaque diapositive
_ACTIVE_VISION_MODEL: Optional[str] = None


def clean_extracted_text(text: str) -> str:
    """Normalise les espaces, sauts de ligne, artefacts PDF et bruit de sommaire (TOC)."""
    if not text:
        return ""
    text = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    filtered_lines: list[str] = []
    for raw_line in text.split("\n"):
        line = re.sub(r"[ \t]+", " ", raw_line).strip()
        if not line:
            filtered_lines.append("")
            continue
        if _TOC_DOT_LEADER_RE.search(line):
            continue
        if _STANDALONE_PAGE_NUM_RE.match(line):
            continue
        if _DECORATIVE_LINE_RE.match(line):
            continue
        filtered_lines.append(line)
    cleaned = "\n".join(filtered_lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _clean_vision_text(text: str) -> str:
    """Nettoie une transcription Vision en préservant les tableaux Markdown, le code et le LaTeX."""
    if not text:
        return ""
    cleaned = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n").strip()
    if cleaned.startswith("```") and cleaned.endswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 3 and lines[0].strip().lower() in ("```", "```markdown", "```md", "```text"):
            cleaned = "\n".join(lines[1:-1]).strip()
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _page_has_embedded_images(page: Any) -> bool:
    """Détecte de façon fiable la présence d'images intégrées (y compris via XObject)."""
    try:
        imgs = getattr(page, "images", None)
        if imgs and len(imgs) > 0:
            return True
    except Exception as exc:
        logger.debug("Inspection page.images partielle : %s", exc)

    try:
        resources = page.get("/Resources")
        if resources and "/XObject" in resources:
            xobjs = resources["/XObject"].get_object()
            for obj_ref in xobjs.values():
                obj = obj_ref.get_object()
                if obj.get("/Subtype") in ("/Image", "/Form"):
                    return True
    except Exception:
        pass
    return False


def _render_pages_to_jpeg(pdf_path: Path, page_numbers: list[int]) -> dict[int, bytes]:
    """Rend une sélection de pages PDF (1-indexées) en JPEG nets via pypdfium2."""
    if not page_numbers:
        return {}
    try:
        import pypdfium2 as pdfium
    except Exception as exc:
        logger.error("pypdfium2 introuvable ou impossible à importer pour Vision OCR : %s", exc)
        return {}

    rendered: dict[int, bytes] = {}
    doc = None
    try:
        doc = pdfium.PdfDocument(str(pdf_path))
        total_pages = len(doc)
        for page_num in page_numbers:
            idx = page_num - 1
            if idx < 0 or idx >= total_pages:
                continue
            page = None
            bitmap = None
            try:
                page = doc[idx]
                bitmap = page.render(scale=1.8)
                pil_img = bitmap.to_pil()
                if pil_img.mode != "RGB":
                    pil_img = pil_img.convert("RGB")
                max_dim = 1600
                if max(pil_img.width, pil_img.height) > max_dim:
                    pil_img.thumbnail((max_dim, max_dim))
                buf = io.BytesIO()
                pil_img.save(buf, format="JPEG", quality=86, optimize=True)
                rendered[page_num] = buf.getvalue()
            except Exception as exc:
                logger.error("Échec rendu pypdfium2 sur %s page %s : %s", pdf_path.name, page_num, exc)
            finally:
                if bitmap is not None:
                    try:
                        bitmap.close()
                    except Exception:
                        pass
                if page is not None:
                    try:
                        page.close()
                    except Exception:
                        pass
    except Exception as exc:
        logger.error("Impossible d'ouvrir %s avec pypdfium2 : %s", pdf_path, exc)
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception:
                pass
    return rendered


def _call_gemini_vision_ocr(
    image_bytes: bytes,
    *,
    api_key: str,
    primary_model: str,
    page_number: int,
) -> str:
    """Appelle Gemini Vision (inline_data JPEG) sur une page avec bascule sticky et logs explicites."""
    global _ACTIVE_VISION_MODEL
    b64_img = base64.b64encode(image_bytes).decode("ascii")

    ordered: list[str] = []
    for candidate in (_ACTIVE_VISION_MODEL, primary_model, *_VISION_FALLBACK_MODELS):
        if candidate and candidate not in ordered:
            ordered.append(candidate)

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": _VISION_OCR_PROMPT},
                    {
                        "inline_data": {
                            "mime_type": "image/jpeg",
                            "data": b64_img,
                        }
                    },
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.05,
            "maxOutputTokens": 2048,
        },
    }

    for idx, model_name in enumerate(ordered):
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_name}:generateContent?key={api_key}"
        )
        try:
            resp = requests.post(url, json=payload, timeout=(6, 28))
        except requests.exceptions.Timeout:
            logger.error("Gemini Vision TIMEOUT page %s sur %s", page_number, model_name)
            if idx + 1 < len(ordered):
                continue
            return ""
        except requests.exceptions.RequestException as exc:
            logger.error("Gemini Vision erreur réseau page %s (%s) : %s", page_number, model_name, exc)
            if idx + 1 < len(ordered):
                continue
            return ""

        if resp.status_code == 200:
            try:
                data = resp.json()
                cands = data.get("candidates", [])
                if not cands:
                    logger.warning("Gemini Vision réponse sans candidats page %s (%s)", page_number, model_name)
                    return ""
                parts = cands[0].get("content", {}).get("parts", [])
                text = "\n".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
                _ACTIVE_VISION_MODEL = model_name
                return _clean_vision_text(text)
            except Exception as exc:
                logger.error("Gemini Vision erreur parsing JSON page %s (%s) : %s", page_number, model_name, exc)
                return ""

        snippet = resp.text[:240].replace("\n", " ")
        if resp.status_code in (401, 403):
            logger.error("Gemini Vision authentification refusée HTTP %s (%s) : %s", resp.status_code, model_name, snippet)
            return ""

        logger.warning(
            "Gemini Vision HTTP %s page %s sur %s : %s",
            resp.status_code,
            page_number,
            model_name,
            snippet,
        )
        if resp.status_code in (404, 429, 500, 503) and idx + 1 < len(ordered):
            continue
        return ""

    return ""


def _merge_pypdf_and_vision(pypdf_text: str, vision_text: str) -> str:
    """Fusionne proprement le texte pypdf et la transcription Vision sans duplications."""
    if not vision_text:
        return pypdf_text
    if not pypdf_text or len(pypdf_text) < 80:
        return vision_text

    py_tokens = {t for t in re.findall(r"[a-zA-Z0-9À-ÿ]{3,}", pypdf_text.lower())}
    vis_tokens = {t for t in re.findall(r"[a-zA-Z0-9À-ÿ]{3,}", vision_text.lower())}
    if py_tokens and (len(py_tokens & vis_tokens) / len(py_tokens)) >= 0.60:
        return vision_text

    return f"{pypdf_text}\n\n{vision_text}"


def extract_pdf_pages(
    pdf_path: Path,
    *,
    enable_vision_ocr: Optional[bool] = None,
    gemini_api_key: Optional[str] = None,
    gemini_model: Optional[str] = None,
) -> list[ExtractedPage]:
    """Extrait le texte page par page de n'importe quel PDF (texte natif + Gemini Vision OCR)."""
    if not pdf_path.exists():
        raise PDFExtractionError(f"Fichier introuvable : {pdf_path}")

    try:
        reader = PdfReader(str(pdf_path))
    except Exception as exc:
        raise PDFExtractionError(f"Impossible de lire le fichier PDF (fichier corrompu ou invalide) : {exc}") from exc

    if getattr(reader, "is_encrypted", False):
        try:
            decrypted = reader.decrypt("")
            if not decrypted:
                raise PDFExtractionError(
                    "Ce fichier PDF est protégé par mot de passe et ne peut pas être indexé."
                )
        except PDFExtractionError:
            raise
        except Exception as exc:
            raise PDFExtractionError(
                f"Ce fichier PDF est chiffré et illisible sans mot de passe : {exc}"
            ) from exc

    try:
        page_list = list(reader.pages)
    except Exception as exc:
        raise PDFExtractionError(f"Impossible de parcourir les pages du PDF : {exc}") from exc

    if len(page_list) == 0:
        raise PDFExtractionError("Le fichier PDF ne contient aucune page.")

    # 1) Extraction texte pypdf + détection universelle des pages images / scannées / faibles en texte
    raw_entries: list[tuple[int, str, bool]] = []
    ocr_candidates: list[int] = []

    for index, page in enumerate(page_list, start=1):
        try:
            raw_text = page.extract_text() or ""
        except Exception as exc:
            logger.warning("pypdf extract_text échec page %s (%s) : %s", index, pdf_path.name, exc)
            raw_text = ""
        cleaned = clean_extracted_text(raw_text)
        has_images = _page_has_embedded_images(page)

        raw_entries.append((index, cleaned, has_images))
        if len(cleaned) < 140 or (has_images and len(cleaned) < 600):
            ocr_candidates.append(index)

    # 2) Gemini Vision OCR en parallèle (désactivé automatiquement hors-ligne / tests tfidf)
    api_key = (
        gemini_api_key
        if gemini_api_key is not None
        else os.getenv("GEMINI_API_KEY", "").strip()
    )
    model_name = (
        gemini_model
        if gemini_model is not None
        else os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
    )
    is_offline_test = os.getenv("EMBEDDING_PROVIDER", "").strip().lower() == "tfidf"
    should_run_vision = (
        bool(ocr_candidates)
        and bool(api_key)
        and (enable_vision_ocr is True or (enable_vision_ocr is None and not is_offline_test))
    )

    if ocr_candidates and not should_run_vision and not is_offline_test:
        logger.warning(
            "Vision OCR ignoré pour %s (%d pages visuelles) : GEMINI_API_KEY absent ou OCR désactivé.",
            pdf_path.name,
            len(ocr_candidates),
        )

    vision_results: dict[int, str] = {}
    if should_run_vision:
        rendered_images = _render_pages_to_jpeg(pdf_path, ocr_candidates)
        if rendered_images:
            logger.info(
                "Gemini Vision OCR lancé sur %d/%d page(s) de %s : pages=%s",
                len(rendered_images),
                len(page_list),
                pdf_path.name,
                sorted(rendered_images.keys()),
            )
            max_workers = min(4, len(rendered_images))
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                future_map = {
                    pool.submit(
                        _call_gemini_vision_ocr,
                        img_bytes,
                        api_key=api_key,
                        primary_model=model_name,
                        page_number=pnum,
                    ): pnum
                    for pnum, img_bytes in rendered_images.items()
                }
                for fut in as_completed(future_map):
                    pnum = future_map[fut]
                    try:
                        vtext = fut.result()
                        if vtext and len(vtext) >= 15:
                            vision_results[pnum] = vtext
                        else:
                            logger.warning("Vision OCR page %s (%s) : sortie vide ou trop courte.", pnum, pdf_path.name)
                    except Exception as exc:
                        logger.error("Exception Vision OCR page %s (%s) : %s", pnum, pdf_path.name, exc)
            logger.info(
                "Gemini Vision OCR terminé pour %s : %d/%d page(s) transcrites avec succès.",
                pdf_path.name,
                len(vision_results),
                len(rendered_images),
            )

    # 3) Assemblage final page par page avec marquage ocr_used
    pages: list[ExtractedPage] = []
    for index, cleaned, _ in raw_entries:
        vtext = vision_results.get(index, "")
        if vtext:
            merged = _merge_pypdf_and_vision(cleaned, vtext)
            if merged:
                pages.append(ExtractedPage(page_number=index, text=merged, ocr_used=True))
        elif cleaned:
            pages.append(ExtractedPage(page_number=index, text=cleaned, ocr_used=False))

    if not pages:
        raise PDFExtractionError(
            "Aucun texte exploitable n'a été extrait du PDF (document probablement scanné sans couche texte OCR)."
        )

    return pages
