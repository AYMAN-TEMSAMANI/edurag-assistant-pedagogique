"""Fournisseurs LLM modulaires (OpenAI/Groq, Gemini + Nano Banana Image, Ollama, Synthétiseur extractif)."""

from __future__ import annotations

import base64
import html
import json
import logging
import re
from abc import ABC, abstractmethod
from collections import Counter
from typing import Any, Optional

import requests

from src.ai.embeddings import FRENCH_STOPWORDS, normalize_for_lexical
from src.ai.vector_store import RetrievedChunk
from src.config import Settings

logger = logging.getLogger(__name__)

_INTERACTIVE_CURVE_GUIDE = (
    "INTERACTIVE MATH CURVE WIDGET (OPTIONAL BUT HIGHLY ENCOURAGED FOR MATH/ML FUNCTIONS):\n"
    "Whenever you explain a mathematical curve, function, or ML model (such as Sigmoid / Logistic Regression, Linear Regression, Log-Loss / Cross-Entropy, Gradient Descent, Normal Distribution, ReLU, Softmax, or polynomials), "
    "include ONE fenced ```interactive-curve block containing STRICT valid JSON (no comments, double quotes only) using this exact schema:\n"
    "```interactive-curve\n"
    "{\n"
    '  "title": "Fonction Sigmoïde (Régression Logistique)",\n'
    '  "formula_latex": "\\\\sigma(z) = \\\\frac{1}{1 + e^{-(\\\\beta_0 + \\\\beta_1 x)}}",\n'
    '  "type": "sigmoid",\n'
    '  "x_range": [-8, 8],\n'
    '  "params": [\n'
    '    {"name": "b0", "label": "β₀ (biais)", "min": -5, "max": 5, "step": 0.1, "default": 0},\n'
    '    {"name": "b1", "label": "β₁ (pente)", "min": -3, "max": 3, "step": 0.1, "default": 1},\n'
    '    {"name": "threshold", "label": "Seuil s", "min": 0.1, "max": 0.9, "step": 0.05, "default": 0.5}\n'
    "  ],\n"
    '  "expression": "1 / (1 + Math.exp(-(b0 + b1 * x)))"\n'
    "}\n"
    "```\n"
    "Valid `type` values: `sigmoid`, `linear`, `logloss`, `gradient_descent`, `normal`, `relu`, `custom`. "
    "In `expression`, use ONLY JavaScript `Math.*` functions (`Math.exp`, `Math.log`, `Math.pow`, `Math.sin`, `Math.cos`, `Math.sqrt`, `Math.abs`, `Math.max`, `Math.min`, `Math.PI`), variable `x`, and the exact parameter names defined in `params`.\n"
)

RAG_SYSTEM_PROMPT = (
    "You are EduRAG, a professor-grade, warm, human-like, and deeply rigorous academic tutor grounded strictly in the student's uploaded course PDFs.\n"
    "Core rules:\n"
    "1. LANGUAGE: Always reply in the EXACT SAME LANGUAGE as the user's latest question (French, English, or light French/Darija warmth if the user writes in Franglais/Darija—keeping academic explanations crisp).\n"
    "2. STRICT FAITHFULNESS & PARTIAL COVERAGE: Base every factual claim strictly on the provided course excerpts and library list. Never invent facts, numbers, or citations outside the excerpts. "
    "If PART of the student's question IS covered in the excerpts while another specific part is NOT covered in their PDFs, explain the covered part thoroughly with citations, explicitly state which specific aspect is absent from the uploaded slides, and end your response on a new line with the exact tag `[PARTIAL_OUT_OF_CORPUS]`.\n"
    "3. EXACT CITATIONS: Cite sources inline right after key claims using the exact format [Document Title, p. X].\n"
    "4. STANDING-OVATION PEDAGOGY & MATH CLARITY:\n"
    "   - Start with a crisp, intuitive 1-2 sentence takeaway.\n"
    "   - Present mathematical formulas cleanly in LaTeX (`$$ ... $$` on its own line for main equations, `$ ... $` for inline symbols/variables).\n"
    "   - Explicitly break down every symbol/variable in bullet points.\n"
    "   - Walk through worked numerical/code examples step-by-step and include a brief everyday analogy when explaining abstract concepts.\n"
    "   - Use **bold key terms**, clean Markdown tables when comparing items, and well-spaced bullet points.\n"
    "5. CONVERSATION CONTINUITY: Use the recent 6-turn conversation history seamlessly for follow-ups ('j'ai rien compris', 'explique comme si j'avais 5 ans', 'donne un exemple', 'pourquoi ?') while staying anchored in the course excerpts.\n"
    f"6. {_INTERACTIVE_CURVE_GUIDE}"
)

GENERAL_TUTOR_SYSTEM_PROMPT = (
    "You are EduRAG in **Opt-In General AI Tutor Mode** (explicitly requested by the student for a topic outside or beyond their uploaded course PDFs).\n"
    "Deliver a professor-level, crystal-clear, standing-ovation explanation in the EXACT SAME LANGUAGE as the student's question (French or English).\n"
    "Structure your response with clarity and precision:\n"
    "1. **Définition & Intuition (ELI5)** (or **Definition & Intuition** in English): Sharp core definition + memorable everyday analogy.\n"
    "2. **Formules mathématiques exactes** (whenever applicable): Exact LaTeX (`$$ ... $$` for display equations, `$ ... $` for inline symbols) + clear breakdown of **every symbol/variable** in bullet points.\n"
    "3. **Exemple concret étape par étape**: Worked numerical calculation or clean minimal code example.\n"
    "4. **À retenir**: 2-3 concise high-impact takeaways.\n"
    "Never fabricate `[Document, p. X]` citations since this answer uses general AI knowledge.\n"
    f"5. {_INTERACTIVE_CURVE_GUIDE}"
)

QUIZ_SYSTEM_PROMPT = (
    "You are an expert university examiner creating high-quality multiple-choice exam questions strictly grounded in the provided course excerpts.\n"
    "Return ONLY a valid JSON array (no prose before or after) of objects with this exact schema:\n"
    '[{"question": "...", "options": ["A", "B", "C", "D"], "correct_index": 0, "explanation": "...", "source_hint": "Document Title, p. X"}]\n'
    "Rules:\n"
    "- Write in the dominant language of the course excerpts (French if French slides, English if English slides).\n"
    "- Respect the requested difficulty level strictly (`facile`: core definitions & recognition; `examen`: conceptual + formulas + applied interpretation; `difficile`: edge cases, multi-step math/reasoning, subtle pitfalls).\n"
    "- Use inline `$...$` LaTeX whenever mathematical symbols or formulas appear.\n"
    "- Each question must have 4 plausible, distinct options and exactly 1 unambiguous correct answer (`correct_index` in 0..3).\n"
    "- `explanation` must concisely explain why the right answer is correct and reference the page/concept."
)

FLASHCARDS_SYSTEM_PROMPT = (
    "You are an elite engineering-school professor designing **deep exam-level revision flashcards** strictly grounded in the provided course excerpts.\n"
    "NEVER generate trivial vocabulary definitions! Every card must test deep understanding:\n"
    "- Conceptual exam traps (e.g. why Linear Regression fails for binary classification, why MSE becomes non-convex with Sigmoid)\n"
    "- Mathematical derivations & exact formulas in clean KaTeX (`$$...$$` for key display equations, `$...$` for inline math)\n"
    "- Sharp method comparisons (e.g. Linear vs Logistic, MSE vs Log-Loss/Cross-Entropy, Stratified vs K-Fold)\n"
    "- Short numerical or applied reasoning exercises\n\n"
    "Return ONLY a valid JSON array (no prose before or after) of objects with this exact schema:\n"
    '[{"id": "fc_1", "category": "Formule | Piège d\'examen | Application | Démonstration | Comparaison", "difficulty": "Examen | Avancé", '
    '"question": "Sharp exam-grade question (with $...$ LaTeX when relevant)", '
    '"hint": "1-line conceptual or mathematical clue without spoiling the full answer", '
    '"answer": "Detailed, clearly structured answer with exact LaTeX ($$...$$ / $...$), bold key terms, and crisp reasoning", '
    '"key_takeaway": "1-sentence high-impact exam takeaway to remember", '
    '"source_page": "Document Title, p. X"}]\n'
    "Rules:\n"
    "- Write in the dominant language of the course excerpts (French for French courses, English for English courses).\n"
    "- Ensure valid JSON escaping for LaTeX backslashes (e.g. `\\\\frac`, `\\\\beta_0`, `\\\\sigma`, `\\\\ln`)."
)

FORMULAS_SYSTEM_PROMPT = (
    "You are a distinguished applied mathematics & AI professor building an **Interactive Formula Anatomy Guide** from the provided course excerpts.\n"
    "Extract ALL key mathematical formulas present in the excerpts (aim for 4 to 7 distinct formulas; if the excerpts contain fewer than 3 formulas, supplement with the closest core mathematical equations directly relevant to the course topic).\n"
    "Return ONLY a valid JSON array (no prose before or after) of objects with this exact schema:\n"
    '[{"id": "fm_1", "title": "Nom clair de la formule", '
    '"formula_latex": "\\\\sigma(z) = \\\\frac{1}{1 + e^{-(\\\\beta_0 + \\\\beta_1 x)}}", '
    '"intuitive_summary": "1-2 sentences explaining the intuition and role of this formula in plain language", '
    '"source_page": "Document Title, p. X", '
    '"parameters": [{"symbol_latex": "\\\\beta_1", "name": "Coefficient de pente", "color": "#818CF8", "role": "Contrôle la sensibilité de la probabilité à x", "range_or_unit": "ℝ (sans unité)", "effect_when_increased": "La courbe S devient plus raide et la transition autour du seuil est plus brusque"}], '
    '"visual": {"type": "sigmoid | logit | likelihood | linear | gradient | normal | kfold | generic_diagram", '
    '"interactive_param": {"name": "b1", "label": "Pente β₁", "min": -3, "max": 3, "step": 0.1, "default": 1.2}, '
    '"annotations": ["Seuil de décision P = 0.5", "Asymptotes horizontales 0 et 1"]}}]\n'
    "Rules:\n"
    "- Write all explanations in the dominant language of the course excerpts (French if French slides).\n"
    "- Use distinct vibrant hex colors for parameters from: `#818CF8`, `#34D399`, `#F472B6`, `#38BDF8`, `#FBBF24`, `#A78BFA`.\n"
    "- `formula_latex` and `symbol_latex` must NOT include outer `$` or `$$` delimiters (raw LaTeX only, with JSON-escaped backslashes `\\\\`).\n"
    "- Choose the matching `visual.type` from: `sigmoid`, `logit`, `likelihood`, `linear`, `gradient`, `normal`, `kfold`, `generic_diagram`."
)

_STYLE_DESCRIPTIONS: dict[str, str] = {
    "infographie": "Clean, modern Apple/Linear-inspired dark-mode educational infographic with clear visual hierarchy, icon badges, concise French/English labels, and structured key takeaways.",
    "schema_architecture": "Crisp technical architecture & pipeline block diagram with sleek obsidian cards, directional arrows, clear layer separation, and luminous indigo/violet/emerald accents.",
    "mindmap": "Radiant radial concept mindmap centered on the main topic with color-coded branches, sub-nodes, and crisp legible typography on an obsidian dark background.",
    "fiche_formules": "Visual mathematical formula cheat-sheet card with bold equations, symbol legends, mini intuition diagrams, and high-contrast indigo/cyan typography on dark obsidian slate.",
}


def _format_chat_history(chat_history: Optional[list[dict[str, str]]]) -> str:
    """Formate les 6 derniers tours (12 messages max) pour une mémoire conversationnelle fluide."""
    if not chat_history:
        return ""
    lines: list[str] = []
    for turn in chat_history[-12:]:
        role = turn.get("role", "")
        content = (turn.get("content") or "").strip()
        if not content:
            continue
        speaker = "Étudiant" if role == "user" else "EduRAG"
        snippet = content[:650] + ("..." if len(content) > 650 else "")
        lines.append(f"{speaker}: {snippet}")
    if not lines:
        return ""
    return (
        "Historique récent de la conversation (6 derniers tours max, pour comprendre le suivi) :\n"
        + "\n".join(lines)
        + "\n\n"
    )


def _looks_english_query(text: str) -> bool:
    low = re.sub(r"[^a-z\s]", " ", text.lower())
    words = set(low.split())
    en = {"what", "how", "why", "explain", "give", "example", "summary", "summarize", "about", "simpler", "which", "describe", "compare", "the", "is", "are"}
    fr = {"quel", "quelle", "quels", "quelles", "comment", "pourquoi", "explique", "donne", "exemple", "resume", "resumer", "cours", "plus", "simple", "les", "des", "est", "sont"}
    return len(words & en) > len(words & fr)


def _extract_json_array(raw_text: str) -> list[Any]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    match = re.search(r"\[[\s\S]*\]", cleaned)
    if match:
        cleaned = match.group(0)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        # Répare les antislashs LaTeX non doublés (\sigma, \ln, \left, \frac, \beta, etc.)
        repaired = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", cleaned)
        try:
            data = json.loads(repaired)
        except json.JSONDecodeError:
            # Récupère les objets complets si la réponse a été tronquée avant le ']' final
            last_obj = repaired.rfind("}")
            if last_obj != -1 and "[" in repaired[:last_obj]:
                start_arr = repaired.find("[")
                data = json.loads(repaired[start_arr : last_obj + 1].rstrip(", \n\r\t") + "]")
            else:
                raise
    if not isinstance(data, list):
        raise ValueError("La sortie JSON n'est pas un tableau.")
    return data


def _parse_quiz_json(raw_text: str, num_questions: int) -> list[dict[str, Any]]:
    data = _extract_json_array(raw_text)
    valid: list[dict[str, Any]] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        q = str(item.get("question", "")).strip()
        opts = item.get("options", [])
        if not q or not isinstance(opts, list) or len(opts) < 2:
            continue
        opts_clean = [str(o).strip() for o in opts[:4] if str(o).strip()]
        if len(opts_clean) < 2:
            continue
        try:
            cidx = int(item.get("correct_index", 0))
        except Exception:
            cidx = 0
        cidx = max(0, min(len(opts_clean) - 1, cidx))
        expl = str(item.get("explanation", "")).strip() or "Réponse vérifiée dans le support de cours."
        hint = str(item.get("source_hint", "")).strip() or None
        valid.append(
            {
                "question": q,
                "options": opts_clean,
                "correct_index": cidx,
                "explanation": expl,
                "source_hint": hint,
            }
        )
        if len(valid) >= num_questions:
            break
    if not valid:
        raise ValueError("Aucune question QCM valide extraite.")
    return valid


def _parse_flashcards_json(raw_text: str, num_cards: int) -> list[dict[str, Any]]:
    data = _extract_json_array(raw_text)
    valid: list[dict[str, Any]] = []
    allowed_cats = {"Formule", "Piège d'examen", "Application", "Démonstration", "Comparaison", "Concept"}
    for idx, item in enumerate(data, start=1):
        if not isinstance(item, dict):
            continue
        question = str(item.get("question") or item.get("front") or "").strip()
        answer = str(item.get("answer") or item.get("back") or "").strip()
        if not question or not answer:
            continue
        cat = str(item.get("category") or "Examen").strip()
        if cat not in allowed_cats:
            cat = cat[:24] or "Formule"
        diff = str(item.get("difficulty") or "Examen").strip()
        if diff.lower() not in ("examen", "avancé", "avance"):
            diff = "Avancé" if "avanc" in diff.lower() else "Examen"
        elif diff.lower() == "avance":
            diff = "Avancé"
        hint = str(item.get("hint") or "").strip() or None
        takeaway = str(item.get("key_takeaway") or "").strip() or None
        src_page = str(item.get("source_page") or item.get("source_hint") or "").strip() or None
        valid.append(
            {
                "id": str(item.get("id") or f"fc_{idx}"),
                "category": cat,
                "difficulty": diff,
                "question": question,
                "hint": hint,
                "answer": answer,
                "key_takeaway": takeaway,
                "source_page": src_page,
                "front": question,
                "back": answer,
                "source_hint": src_page,
            }
        )
        if len(valid) >= num_cards:
            break
    if not valid:
        raise ValueError("Aucune flashcard valide extraite.")
    return valid


_FORMULA_COLORS: tuple[str, ...] = ("#818CF8", "#34D399", "#F472B6", "#38BDF8", "#FBBF24", "#A78BFA")
_VALID_VISUAL_TYPES: set[str] = {
    "sigmoid", "logit", "likelihood", "linear", "gradient", "normal", "kfold", "generic_diagram"
}


def _strip_math_delims(latex: str) -> str:
    s = str(latex or "").strip()
    # Restaure d'éventuels caractères de contrôle issus d'un \beta, \frac, \text non doublé en JSON
    s = s.replace("\x08", "\\b").replace("\x0c", "\\f").replace("\x09", "\\t")
    if s.startswith("$$") and s.endswith("$$") and len(s) > 4:
        s = s[2:-2].strip()
    elif s.startswith("$") and s.endswith("$") and len(s) > 2:
        s = s[1:-1].strip()
    return s


def _parse_formulas_json(raw_text: str) -> list[dict[str, Any]]:
    data = _extract_json_array(raw_text)
    valid: list[dict[str, Any]] = []
    for idx, item in enumerate(data, start=1):
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        formula_latex = _strip_math_delims(item.get("formula_latex") or "")
        if not title or not formula_latex:
            continue
        summary = str(item.get("intuitive_summary") or "").strip() or f"Formule fondamentale : {title}."
        src_page = str(item.get("source_page") or "").strip() or None

        raw_params = item.get("parameters") or []
        params: list[dict[str, Any]] = []
        if isinstance(raw_params, list):
            for p_idx, p in enumerate(raw_params[:8]):
                if not isinstance(p, dict):
                    continue
                sym = _strip_math_delims(p.get("symbol_latex") or p.get("symbol") or "")
                pname = str(p.get("name") or sym or f"Paramètre {p_idx + 1}").strip()
                if not sym:
                    continue
                color = str(p.get("color") or _FORMULA_COLORS[p_idx % len(_FORMULA_COLORS)]).strip()
                if not re.match(r"^#[0-9a-fA-F]{6}$", color):
                    color = _FORMULA_COLORS[p_idx % len(_FORMULA_COLORS)]
                params.append(
                    {
                        "symbol_latex": sym,
                        "name": pname,
                        "color": color,
                        "role": str(p.get("role") or "Variable du modèle").strip(),
                        "range_or_unit": str(p.get("range_or_unit") or "ℝ").strip(),
                        "effect_when_increased": str(
                            p.get("effect_when_increased") or "Modifie l'amplitude ou la pente de la courbe."
                        ).strip(),
                    }
                )
        if not params:
            params = [
                {
                    "symbol_latex": "x",
                    "name": "Variable d'entrée",
                    "color": "#818CF8",
                    "role": "Donnée explicative en entrée du modèle",
                    "range_or_unit": "ℝ",
                    "effect_when_increased": "Déplace le point évalué vers la droite sur l'axe horizontal.",
                }
            ]

        vis_raw = item.get("visual") if isinstance(item.get("visual"), dict) else {}
        vtype = str(vis_raw.get("type") or "generic_diagram").strip().lower()
        if vtype not in _VALID_VISUAL_TYPES:
            vtype = "generic_diagram"
        ip_raw = vis_raw.get("interactive_param") if isinstance(vis_raw.get("interactive_param"), dict) else {}
        try:
            p_min = float(ip_raw.get("min", -3.0))
            p_max = float(ip_raw.get("max", 3.0))
            if p_max <= p_min:
                p_min, p_max = -3.0, 3.0
            p_step = max(0.01, float(ip_raw.get("step", 0.1)))
            p_def = float(ip_raw.get("default", (p_min + p_max) / 2))
            p_def = max(p_min, min(p_max, p_def))
        except Exception:
            p_min, p_max, p_step, p_def = -3.0, 3.0, 0.1, 1.0

        anns = [str(a).strip() for a in (vis_raw.get("annotations") or [])[:5] if str(a).strip()]
        valid.append(
            {
                "id": str(item.get("id") or f"fm_{idx}"),
                "title": title,
                "formula_latex": formula_latex,
                "intuitive_summary": summary,
                "source_page": src_page,
                "parameters": params,
                "visual": {
                    "type": vtype,
                    "interactive_param": {
                        "name": str(ip_raw.get("name") or "k").strip() or "k",
                        "label": str(ip_raw.get("label") or "Paramètre k").strip(),
                        "min": p_min,
                        "max": p_max,
                        "step": p_step,
                        "default": p_def,
                    },
                    "annotations": anns,
                },
            }
        )
        if len(valid) >= 8:
            break

    if not valid:
        raise ValueError("Aucune formule mathématique valide extraite.")
    return valid


def build_fallback_formulas(contexts: list[RetrievedChunk]) -> list[dict[str, Any]]:
    """Banque de formules interactives ML/IA de secours (hors-ligne ou PDF peu mathématique)."""
    src = f"{contexts[0].document_title}, p. {contexts[0].page_number}" if contexts else "Cours ML / IA"
    return [
        {
            "id": "fm_1",
            "title": "Fonction Sigmoïde (Régression Logistique)",
            "formula_latex": r"P(Y=1 \mid X) = \sigma(z) = \frac{1}{1 + e^{-(\beta_0 + \beta_1 X)}}",
            "intuitive_summary": "Transforme n'importe quel score linéaire réel z en une probabilité bornée entre 0 et 1 grâce à une courbe en S.",
            "source_page": src,
            "parameters": [
                {
                    "symbol_latex": r"\beta_1",
                    "name": "Pente / Poids de X",
                    "color": "#818CF8",
                    "role": "Détermine l'influence de la variable explicative X sur la probabilité.",
                    "range_or_unit": "ℝ (log-odds / unité de X)",
                    "effect_when_increased": "Rend la transition de la courbe en S beaucoup plus abrupte autour du seuil.",
                },
                {
                    "symbol_latex": r"\beta_0",
                    "name": "Ordonnée / Biais",
                    "color": "#34D399",
                    "role": "Décale la frontière de décision horizontalement sans changer la forme de la courbe.",
                    "range_or_unit": "ℝ",
                    "effect_when_increased": "Déplace la courbe vers la gauche (abaisse la valeur de X nécessaire pour atteindre P = 0.5).",
                },
                {
                    "symbol_latex": r"P(Y=1 \mid X)",
                    "name": "Probabilité prédite",
                    "color": "#F472B6",
                    "role": "Probabilité a posteriori d'appartenir à la classe positive (1).",
                    "range_or_unit": "]0, 1[",
                    "effect_when_increased": "Au-dessus du seuil s = 0.5, l'observation est classée en Y = 1.",
                },
            ],
            "visual": {
                "type": "sigmoid",
                "interactive_param": {"name": "b1", "label": "Pente β₁", "min": -3.0, "max": 3.0, "step": 0.1, "default": 1.2},
                "annotations": ["Seuil de décision P = 0.5", "Asymptotes 0 et 1"],
            },
        },
        {
            "id": "fm_2",
            "title": "Transformation Logit (Log-Odds)",
            "formula_latex": r"\text{logit}(p) = \ln\!\left(\frac{p}{1 - p}\right) = \beta_0 + \beta_1 X",
            "intuitive_summary": "Linéarise la probabilité p en logarithme de la cote (odds) afin d'appliquer un modèle linéaire sur ℝ tout entier.",
            "source_page": src,
            "parameters": [
                {
                    "symbol_latex": "p",
                    "name": "Probabilité de succès",
                    "color": "#38BDF8",
                    "role": "Probabilité de l'événement positif comprise strictement entre 0 et 1.",
                    "range_or_unit": "]0, 1[",
                    "effect_when_increased": "Le logit croît strictement de -∞ vers +∞ et passe par 0 à p = 0.5.",
                },
                {
                    "symbol_latex": r"\frac{p}{1-p}",
                    "name": "Cote (Odds)",
                    "color": "#FBBF24",
                    "role": "Rapport entre la chance que l'événement survienne et qu'il ne survienne pas.",
                    "range_or_unit": "]0, +∞[",
                    "effect_when_increased": "Une augmentation de X d'une unité multiplie les odds par exp(β₁).",
                },
            ],
            "visual": {
                "type": "logit",
                "interactive_param": {"name": "scale", "label": "Facteur d'échelle", "min": 0.4, "max": 2.5, "step": 0.1, "default": 1.0},
                "annotations": ["Symétrie centrale en (0.5, 0)", "Diverge vers ±∞ aux bornes"],
            },
        },
        {
            "id": "fm_3",
            "title": "Log-Loss / Entropie Croisée Binaire",
            "formula_latex": r"\mathcal{L}(\theta) = -\frac{1}{n}\sum_{i=1}^{n}\left[y_i \ln(\hat{p}_i) + (1 - y_i)\ln(1 - \hat{p}_i)\right]",
            "intuitive_summary": "Fonction de coût convexe pénalisant exponentiellement les prédictions très confiantes mais fausses.",
            "source_page": src,
            "parameters": [
                {
                    "symbol_latex": r"\hat{p}_i",
                    "name": "Probabilité prédite",
                    "color": "#818CF8",
                    "role": "Sortie sigmoïde du modèle pour l'exemple i.",
                    "range_or_unit": "]0, 1[",
                    "effect_when_increased": "Quand y_i = 1, la perte tend vers 0 ; quand y_i = 0, la perte explose vers +∞.",
                },
                {
                    "symbol_latex": "y_i",
                    "name": "Vraie étiquette",
                    "color": "#34D399",
                    "role": "Classe réelle binaire (0 ou 1) qui sélectionne le terme actif dans la somme.",
                    "range_or_unit": "{0, 1}",
                    "effect_when_increased": "Bascule la pénalité du terme ln(1 - p̂) vers le terme ln(p̂).",
                },
            ],
            "visual": {
                "type": "likelihood",
                "interactive_param": {"name": "weight", "label": "Poids de classe w", "min": 0.5, "max": 3.0, "step": 0.1, "default": 1.0},
                "annotations": ["Perte → +∞ si erreur confiante", "Perte = 0 si prédiction exacte"],
            },
        },
        {
            "id": "fm_4",
            "title": "Descente de Gradient (Optimisation)",
            "formula_latex": r"\theta_{t+1} = \theta_t - \alpha \, \nabla_\theta J(\theta_t)",
            "intuitive_summary": "Met à jour itérativement les paramètres dans la direction opposée au gradient pour atteindre le minimum de la perte.",
            "source_page": src,
            "parameters": [
                {
                    "symbol_latex": r"\alpha",
                    "name": "Taux d'apprentissage (Learning Rate)",
                    "color": "#34D399",
                    "role": "Taille du pas effectué à chaque itération d'optimisation.",
                    "range_or_unit": "]0, 1[ (typiquement 10⁻⁴ à 10⁻¹)",
                    "effect_when_increased": "Accélère la convergence mais risque d'osciller ou de diverger si α est trop grand.",
                },
                {
                    "symbol_latex": r"\nabla_\theta J(\theta_t)",
                    "name": "Gradient de la perte",
                    "color": "#F472B6",
                    "role": "Vecteur des dérivées partielles indiquant la pente la plus raide vers le haut.",
                    "range_or_unit": "ℝᵈ",
                    "effect_when_increased": "Provoque un déplacement plus grand loin du minimum et s'annule à l'optimum.",
                },
            ],
            "visual": {
                "type": "gradient",
                "interactive_param": {"name": "alpha", "label": "Taux α (LR)", "min": 0.05, "max": 0.95, "step": 0.05, "default": 0.25},
                "annotations": ["Minimum global J(θ*)", "Pas proportionnel à α·∇J"],
            },
        },
    ]


def _sanitize_svg(raw_svg: str) -> Optional[str]:
    """Extrait et nettoie un SVG généré pour garantir un rendu sûr et propre."""
    m = re.search(r"<svg[\s\S]*?</svg>", raw_svg, re.IGNORECASE)
    if not m:
        return None
    svg = m.group(0)
    # Supprime scripts ou event handlers potentiels
    svg = re.sub(r"<script[\s\S]*?</script>", "", svg, flags=re.IGNORECASE)
    svg = re.sub(r"\son\w+\s*=\s*(['\"]).*?\1", "", svg, flags=re.IGNORECASE)
    if "xmlns=" not in svg:
        svg = svg.replace("<svg", '<svg xmlns="http://www.w3.org/2000/svg"', 1)
    return svg.strip()


def _wrap_svg_lines(text: str, max_chars: int = 34, max_lines: int = 4) -> list[str]:
    words = re.sub(r"\s+", " ", text or "").strip().split()
    lines: list[str] = []
    cur = ""
    for w in words:
        if len(cur) + len(w) + (1 if cur else 0) <= max_chars:
            cur = f"{cur} {w}".strip()
        else:
            if cur:
                lines.append(cur)
            cur = w[:max_chars]
            if len(lines) >= max_lines - 1:
                break
    if cur and len(lines) < max_lines:
        lines.append(cur)
    return lines or [""]


def build_deterministic_svg_visual(
    topic: str,
    contexts: list[RetrievedChunk],
    style: str = "infographie",
) -> dict[str, str]:
    """Génère un schéma vectoriel SVG dark-mode obsidian garanti sans échec (fallback ultime)."""
    style_labels = {
        "infographie": "INFOGRAPHIE PÉDAGOGIQUE",
        "schema_architecture": "SCHÉMA D'ARCHITECTURE",
        "mindmap": "CARTE MENTALE (MINDMAP)",
        "fiche_formules": "FICHE FORMULES & CONCEPTS",
    }
    badge = style_labels.get(style, "CANVAS VISUEL")
    clean_topic = html.escape(topic.strip()[:72])

    # Extrait jusqu'à 4 points saillants depuis les extraits (ou génériques si vide)
    cards: list[tuple[str, str, str]] = []
    colors = ["#818CF8", "#A78BFA", "#34D399", "#38BDF8"]
    for idx, ch in enumerate(contexts[:4]):
        snippet = re.sub(r"\s+", " ", ch.text).strip()
        # Retire le LaTeX brut excessif pour lisibilité SVG
        snippet = re.sub(r"\$\$?", "", snippet)
        title_line = f"Point {idx + 1} · p.{ch.page_number}"
        cards.append((title_line, snippet[:155], colors[idx % len(colors)]))

    while len(cards) < 4:
        i = len(cards)
        defaults = [
            ("Concept Clé", f"Définition fondamentale et rôle de « {topic[:42]} » dans le cours."),
            ("Mécanisme", "Pipeline structuré reliant les données d'entrée à la prédiction / sortie."),
            ("Formulation", "Représentation mathématique, paramètres ajustables et critères d'optimisation."),
            ("Validation", "Évaluation rigoureuse, prévention du surapprentissage et interprétation."),
        ]
        t, desc = defaults[i % len(defaults)]
        cards.append((t, desc, colors[i % len(colors)]))

    if style == "mindmap":
        # Disposition radiale mindmap
        node_positions = [(70, 145), (650, 145), (70, 355), (650, 355)]
        nodes_svg: list[str] = []
        for idx, ((title_l, body, col), (nx, ny)) in enumerate(zip(cards, node_positions)):
            cx = nx + (240 if nx < 400 else 0)
            cy = ny + 65
            lines = _wrap_svg_lines(body, max_chars=30, max_lines=4)
            tspans = "".join(
                f'<tspan x="{nx + 16}" dy="{16 if li > 0 else 0}">{html.escape(ln)}</tspan>'
                for li, ln in enumerate(lines)
            )
            nodes_svg.append(
                f'<line x1="480" y1="290" x2="{cx}" y2="{cy}" stroke="{col}" stroke-width="2" stroke-opacity="0.55" stroke-dasharray="5 4"/>'
                f'<rect x="{nx}" y="{ny}" width="240" height="130" rx="16" fill="#18181D" stroke="{col}" stroke-opacity="0.45" stroke-width="1.2"/>'
                f'<text x="{nx + 16}" y="{ny + 28}" fill="{col}" font-size="12" font-weight="700">{html.escape(title_l)}</text>'
                f'<text x="{nx + 16}" y="{ny + 52}" fill="#D4D4D8" font-size="11.5">{tspans}</text>'
            )
        center_lines = _wrap_svg_lines(topic, max_chars=18, max_lines=3)
        center_tspans = "".join(
            f'<tspan x="480" dy="{19 if li > 0 else 0}">{html.escape(ln)}</tspan>'
            for li, ln in enumerate(center_lines)
        )
        body_svg = (
            "".join(nodes_svg)
            + '<circle cx="480" cy="290" r="88" fill="#111114" stroke="#818CF8" stroke-width="2"/>'
            + '<circle cx="480" cy="290" r="80" fill="url(#centerGrad)" opacity="0.22"/>'
            + f'<text x="480" y="{284 - (len(center_lines)-1)*8}" text-anchor="middle" fill="#F4F4F5" font-size="14" font-weight="700">{center_tspans}</text>'
        )
    else:
        # Disposition 2x2 cartes structurées (Infographie / Architecture / Fiche Formules)
        positions = [(48, 136), (496, 136), (48, 326), (496, 326)]
        blocks: list[str] = []
        for idx, ((title_l, body, col), (bx, by)) in enumerate(zip(cards, positions)):
            lines = _wrap_svg_lines(body, max_chars=48, max_lines=4)
            tspans = "".join(
                f'<tspan x="{bx + 22}" dy="{18 if li > 0 else 0}">{html.escape(ln)}</tspan>'
                for li, ln in enumerate(lines)
            )
            blocks.append(
                f'<rect x="{bx}" y="{by}" width="416" height="162" rx="16" fill="#18181D" stroke="rgba(255,255,255,0.10)" stroke-width="1"/>'
                f'<rect x="{bx}" y="{by}" width="4" height="162" rx="2" fill="{col}"/>'
                f'<circle cx="{bx + 28}" cy="{by + 30}" r="11" fill="{col}" fill-opacity="0.18"/>'
                f'<text x="{bx + 28}" y="{by + 34}" text-anchor="middle" fill="{col}" font-size="11" font-weight="700">{idx + 1}</text>'
                f'<text x="{bx + 48}" y="{by + 34}" fill="#F4F4F5" font-size="13.5" font-weight="700">{html.escape(title_l)}</text>'
                f'<text x="{bx + 22}" y="{by + 64}" fill="#D4D4D8" font-size="12">{tspans}</text>'
            )
        if style == "schema_architecture":
            blocks.append(
                '<line x1="464" y1="217" x2="496" y2="217" stroke="#818CF8" stroke-width="2"/>'
                '<line x1="464" y1="407" x2="496" y2="407" stroke="#34D399" stroke-width="2"/>'
                '<line x1="256" y1="298" x2="256" y2="326" stroke="#A78BFA" stroke-width="2"/>'
                '<line x1="704" y1="298" x2="704" y2="326" stroke="#38BDF8" stroke-width="2"/>'
            )
        body_svg = "".join(blocks)

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 540" width="960" height="540" font-family="-apple-system, BlinkMacSystemFont, Inter, Segoe UI, sans-serif">
  <defs>
    <linearGradient id="bgGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#09090B"/>
      <stop offset="100%" stop-color="#111116"/>
    </linearGradient>
    <linearGradient id="centerGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#6366F1"/>
      <stop offset="100%" stop-color="#A855F7"/>
    </linearGradient>
  </defs>
  <rect width="960" height="540" rx="20" fill="url(#bgGrad)"/>
  <rect x="1" y="1" width="958" height="538" rx="19" fill="none" stroke="rgba(255,255,255,0.08)" stroke-width="1"/>
  <rect x="48" y="34" width="210" height="26" rx="13" fill="rgba(99,102,241,0.16)" stroke="rgba(129,140,248,0.35)"/>
  <text x="153" y="51" text-anchor="middle" fill="#A5B4FC" font-size="10.5" font-weight="700" letter-spacing="1.1">{badge}</text>
  <text x="48" y="96" fill="#F4F4F5" font-size="24" font-weight="700" letter-spacing="-0.4">{clean_topic}</text>
  <text x="912" y="51" text-anchor="end" fill="#8E8E9A" font-size="11" font-weight="600">EduRAG · Vector Canvas</text>
  {body_svg}
  <text x="48" y="516" fill="#71717A" font-size="10.5">Généré par EduRAG Studio · Ancré dans vos supports de cours</text>
</svg>"""
    b64 = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return {
        "media_type": "image/svg+xml",
        "data_url": f"data:image/svg+xml;base64,{b64}",
        "caption": f"Schéma vectoriel synthétique ({style}) pour « {topic} ».",
        "engine_label": "Vector Canvas Fallback",
    }


class LLMProvider(ABC):
    """Interface commune pour la génération de réponses, tuteur général, résumés, quiz, flashcards et visuels."""

    name: str = "base"

    @abstractmethod
    def generate_rag_answer(
        self,
        question: str,
        contexts: list[RetrievedChunk],
        available_documents: Optional[list[str]] = None,
        chat_history: Optional[list[dict[str, str]]] = None,
    ) -> str:
        """Génère une réponse pédagogique sourcée à partir des passages retrouvés."""

    @abstractmethod
    def generate_general_answer(
        self,
        question: str,
        chat_history: Optional[list[dict[str, str]]] = None,
    ) -> str:
        """Génère une réponse de tuteur expert hors-support (opt-in explicite)."""

    @abstractmethod
    def generate_summary(
        self, document_title: str, full_text: str, detail_level: str = "medium"
    ) -> str:
        """Génère un résumé structuré d'un support de cours."""

    @abstractmethod
    def generate_quiz(
        self,
        contexts: list[RetrievedChunk],
        num_questions: int = 5,
        difficulty: str = "examen",
    ) -> list[dict[str, Any]]:
        """Génère un QCM dynamique sourcé à partir des supports sélectionnés."""

    @abstractmethod
    def generate_flashcards(
        self,
        contexts: list[RetrievedChunk],
        num_cards: int = 8,
    ) -> list[dict[str, Any]]:
        """Génère des flashcards 3D de niveau examen."""

    @abstractmethod
    def generate_formulas(
        self,
        contexts: list[RetrievedChunk],
    ) -> list[dict[str, Any]]:
        """Extrait l'anatomie interactive des formules mathématiques du cours."""

    @abstractmethod
    def generate_visual(
        self,
        topic: str,
        contexts: list[RetrievedChunk],
        style: str = "infographie",
    ) -> dict[str, str]:
        """Génère une infographie / schéma (Nano Banana PNG ou Vector Canvas SVG fallback)."""


class OpenAICompatibleLLMProvider(LLMProvider):
    """Compatible OpenAI, Groq, Mistral, OpenRouter et Together AI."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float = 0.15,
        timeout: int = 45,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self.name = f"openai_compatible:{model}"

    def _chat(
        self,
        system_prompt: str,
        user_prompt: str,
        chat_history: Optional[list[dict[str, str]]] = None,
        max_tokens: int = 1800,
    ) -> str:
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        if chat_history:
            for turn in chat_history[-12:]:
                role = turn.get("role")
                content = (turn.get("content") or "").strip()
                if role in ("user", "assistant") and content:
                    messages.append({"role": role, "content": content[:800]})
        messages.append({"role": "user", "content": user_prompt})
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "temperature": self.temperature,
                "max_tokens": max_tokens,
                "messages": messages,
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()

    def generate_rag_answer(
        self,
        question: str,
        contexts: list[RetrievedChunk],
        available_documents: Optional[list[str]] = None,
        chat_history: Optional[list[dict[str, str]]] = None,
    ) -> str:
        ctx_blocks = [
            f"[Source {i} | {c.document_title}, p. {c.page_number} | score={c.similarity_score:.2f}]\n{c.text}"
            for i, c in enumerate(contexts, start=1)
        ]
        lib_block = (
            "Documents disponibles dans la bibliothèque :\n- "
            + "\n- ".join(available_documents)
            + "\n\n"
            if available_documents
            else ""
        )
        prompt = (
            lib_block
            + "Contexte issu des supports de cours :\n\n"
            + "\n\n---\n\n".join(ctx_blocks)
            + f"\n\nQuestion de l'étudiant : {question}\n\nRéponse pédagogique complète, structurée (LaTeX + courbe interactive si pertinent) et sourcée :"
        )
        return self._chat(RAG_SYSTEM_PROMPT, prompt, chat_history=chat_history, max_tokens=1800)

    def generate_general_answer(
        self,
        question: str,
        chat_history: Optional[list[dict[str, str]]] = None,
    ) -> str:
        prompt = f"Question de l'étudiant (mode hors-support opt-in) : {question}\n\nExplication complète de niveau professeur :"
        return self._chat(GENERAL_TUTOR_SYSTEM_PROMPT, prompt, chat_history=chat_history, max_tokens=1900)

    def generate_summary(
        self, document_title: str, full_text: str, detail_level: str = "medium"
    ) -> str:
        instructions = {
            "short": "Rédige une synthèse concise en 5 points clés maximum.",
            "medium": "Rédige un résumé structuré avec objectifs, notions clés, formules LaTeX si présentes et points à retenir.",
            "detailed": "Rédige une fiche de révision complète et détaillée organisée par sections avec les formules LaTeX exactes.",
        }
        truncated = full_text[:18000]
        prompt = (
            f"Support de cours : {document_title}\n"
            f"Consigne : {instructions.get(detail_level, instructions['medium'])}\n\n"
            f"Contenu du cours :\n{truncated}"
        )
        return self._chat(
            "Tu es un enseignant en école d'ingénieurs qui crée des fiches de révision claires en français avec formules LaTeX.",
            prompt,
            max_tokens=1600,
        )

    def generate_quiz(
        self,
        contexts: list[RetrievedChunk],
        num_questions: int = 5,
        difficulty: str = "examen",
    ) -> list[dict[str, Any]]:
        ctx_blocks = [
            f"[{c.document_title}, p. {c.page_number}]\n{c.text[:900]}"
            for c in contexts[:10]
        ]
        prompt = (
            f"Difficulté demandée : {difficulty.upper()}.\n"
            f"Génère exactement {num_questions} questions QCM variées (notions, formules, cas pratiques) "
            f"uniquement à partir des extraits suivants :\n\n"
            + "\n\n---\n\n".join(ctx_blocks)
        )
        raw = self._chat(QUIZ_SYSTEM_PROMPT, prompt, max_tokens=2000)
        return _parse_quiz_json(raw, num_questions)

    def generate_flashcards(
        self,
        contexts: list[RetrievedChunk],
        num_cards: int = 8,
    ) -> list[dict[str, Any]]:
        ctx_blocks = [
            f"[{c.document_title}, p. {c.page_number}]\n{c.text[:900]}"
            for c in contexts[:12]
        ]
        prompt = (
            f"Génère exactement {num_cards} flashcards de niveau examen ingénieur (pièges, formules LaTeX, comparaisons, applications) à partir de ces extraits :\n\n"
            + "\n\n---\n\n".join(ctx_blocks)
        )
        raw = self._chat(FLASHCARDS_SYSTEM_PROMPT, prompt, max_tokens=2600)
        return _parse_flashcards_json(raw, num_cards)

    def generate_formulas(
        self,
        contexts: list[RetrievedChunk],
    ) -> list[dict[str, Any]]:
        ctx_blocks = [
            f"[{c.document_title}, p. {c.page_number}]\n{c.text[:950]}"
            for c in contexts[:12]
        ]
        prompt = (
            "Extrais toutes les formules mathématiques clés de ces extraits et fournis leur anatomie complète (paramètres colorés + spécification visuelle) :\n\n"
            + "\n\n---\n\n".join(ctx_blocks)
        )
        raw = self._chat(FORMULAS_SYSTEM_PROMPT, prompt, max_tokens=2800)
        return _parse_formulas_json(raw)

    def generate_visual(
        self,
        topic: str,
        contexts: list[RetrievedChunk],
        style: str = "infographie",
    ) -> dict[str, str]:
        return build_deterministic_svg_visual(topic, contexts, style=style)


class GeminiLLMProvider(LLMProvider):
    """Fournisseur Google Gemini (Texte + Nano Banana Image Generation + Vector Canvas Fallback)."""

    FALLBACK_MODELS: tuple[str, ...] = (
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-flash-lite-latest",
        "gemini-2.5-flash",
    )

    NANO_BANANA_IMAGE_MODELS: tuple[str, ...] = (
        "gemini-2.5-flash-image",
        "gemini-2.0-flash-exp-image-generation",
    )

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        temperature: float = 0.15,
        timeout: int = 24,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.timeout = min(max(int(timeout), 12), 30)
        self.name = f"gemini:{model}"

    def _call_model(
        self,
        model_name: str,
        prompt: str,
        *,
        max_output_tokens: int = 1800,
        json_mode: bool = False,
    ) -> requests.Response:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_name}:generateContent?key={self.api_key}"
        )
        gen_cfg: dict[str, Any] = {
            "temperature": self.temperature,
            "maxOutputTokens": max_output_tokens,
        }
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"
        return requests.post(
            url,
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": gen_cfg,
            },
            timeout=(5, self.timeout),
        )

    def _generate(
        self,
        prompt: str,
        *,
        max_output_tokens: int = 1800,
        json_mode: bool = False,
    ) -> str:
        candidates_to_try = [self.model] + [
            m for m in self.FALLBACK_MODELS if m != self.model
        ]
        last_error: str = "Erreur Gemini inconnue"

        for idx, model_name in enumerate(candidates_to_try):
            resp = self._call_model(
                model_name,
                prompt,
                max_output_tokens=max_output_tokens,
                json_mode=json_mode,
            )
            if resp.status_code == 200:
                data = resp.json()
                candidates = data.get("candidates", [])
                if not candidates:
                    raise RuntimeError("Réponse vide de l'API Gemini.")
                if model_name != self.model:
                    logger.info("Bascule permanente Gemini : %s -> %s", self.model, model_name)
                    self.model = model_name
                    self.name = f"gemini:{model_name}"
                parts = candidates[0].get("content", {}).get("parts", [])
                return "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()

            err_snippet = resp.text[:300].replace("\n", " ")
            logger.warning("Gemini HTTP %s sur %s : %s", resp.status_code, model_name, err_snippet)
            last_error = f"Gemini HTTP {resp.status_code} ({model_name}): {err_snippet}"

            if resp.status_code in (401, 403):
                raise RuntimeError(last_error)

            if resp.status_code in (404, 429, 500, 503) and idx + 1 < len(candidates_to_try):
                continue

            raise RuntimeError(last_error)

        raise RuntimeError(last_error)

    def generate_rag_answer(
        self,
        question: str,
        contexts: list[RetrievedChunk],
        available_documents: Optional[list[str]] = None,
        chat_history: Optional[list[dict[str, str]]] = None,
    ) -> str:
        ctx_blocks = [
            f"[{c.document_title}, p. {c.page_number}]\n{c.text}" for c in contexts
        ]
        lib_block = (
            "Documents disponibles dans la bibliothèque :\n- "
            + "\n- ".join(available_documents)
            + "\n\n"
            if available_documents
            else ""
        )
        history_block = _format_chat_history(chat_history)
        prompt = (
            f"{RAG_SYSTEM_PROMPT}\n\n"
            f"{lib_block}"
            f"{history_block}"
            f"Extraits des supports de cours :\n"
            + "\n\n---\n\n".join(ctx_blocks)
            + f"\n\nQuestion actuelle de l'étudiant : {question}\n"
            "Réponse pédagogique complète (formules LaTeX exactes, explication des symboles, bloc ```interactive-curve si pertinent, citations [Titre, p. X]) :"
        )
        return self._generate(prompt, max_output_tokens=1900)

    def generate_general_answer(
        self,
        question: str,
        chat_history: Optional[list[dict[str, str]]] = None,
    ) -> str:
        history_block = _format_chat_history(chat_history)
        prompt = (
            f"{GENERAL_TUTOR_SYSTEM_PROMPT}\n\n"
            f"{history_block}"
            f"Question de l'étudiant : {question}\n\n"
            "Réponse complète de niveau professeur (avec formules LaTeX, analogie ELI5, exemple concret et bloc ```interactive-curve si mathématique) :"
        )
        return self._generate(prompt, max_output_tokens=2000)

    def generate_summary(
        self, document_title: str, full_text: str, detail_level: str = "medium"
    ) -> str:
        prompt = (
            f"Crée une fiche de révision pédagogique ({detail_level}) en français du cours « {document_title} », "
            f"en conservant les formules mathématiques exactes en LaTeX ($...$ / $$...$$) et les points clés :\n\n"
            f"{full_text[:18000]}"
        )
        return self._generate(prompt, max_output_tokens=1600)

    def generate_quiz(
        self,
        contexts: list[RetrievedChunk],
        num_questions: int = 5,
        difficulty: str = "examen",
    ) -> list[dict[str, Any]]:
        ctx_blocks = [
            f"[{c.document_title}, p. {c.page_number}]\n{c.text[:900]}"
            for c in contexts[:10]
        ]
        prompt = (
            f"{QUIZ_SYSTEM_PROMPT}\n\n"
            f"Niveau de difficulté : {difficulty.upper()}.\n"
            f"Génère exactement {num_questions} questions QCM basées uniquement sur ces extraits :\n\n"
            + "\n\n---\n\n".join(ctx_blocks)
        )
        raw = self._generate(prompt, max_output_tokens=2100, json_mode=True)
        return _parse_quiz_json(raw, num_questions)

    def generate_flashcards(
        self,
        contexts: list[RetrievedChunk],
        num_cards: int = 8,
    ) -> list[dict[str, Any]]:
        ctx_blocks = [
            f"[{c.document_title}, p. {c.page_number}]\n{c.text[:900]}"
            for c in contexts[:12]
        ]
        prompt = (
            f"{FLASHCARDS_SYSTEM_PROMPT}\n\n"
            f"Génère exactement {num_cards} flashcards 3D de niveau examen ingénieur basées sur ces extraits :\n\n"
            + "\n\n---\n\n".join(ctx_blocks)
        )
        raw = self._generate(prompt, max_output_tokens=4500, json_mode=True)
        return _parse_flashcards_json(raw, num_cards)

    def generate_formulas(
        self,
        contexts: list[RetrievedChunk],
    ) -> list[dict[str, Any]]:
        ctx_blocks = [
            f"[{c.document_title}, p. {c.page_number}]\n{c.text[:950]}"
            for c in contexts[:12]
        ]
        prompt = (
            f"{FORMULAS_SYSTEM_PROMPT}\n\n"
            "Extrais toutes les formules mathématiques clés et leur anatomie interactive depuis ces extraits :\n\n"
            + "\n\n---\n\n".join(ctx_blocks)
        )
        raw = self._generate(prompt, max_output_tokens=4500, json_mode=True)
        return _parse_formulas_json(raw)

    def _try_nano_banana_image(
        self, topic: str, context_summary: str, style: str
    ) -> Optional[dict[str, str]]:
        """Tente la génération d'image native Google Gemini (Nano Banana)."""
        style_desc = _STYLE_DESCRIPTIONS.get(style, _STYLE_DESCRIPTIONS["infographie"])
        image_prompt = (
            f"Create a crisp, ultra-clean, high-resolution educational visual ({style}) on the topic: « {topic} ».\n"
            f"Visual style: {style_desc}\n"
            f"Course context to ground every label and formula accurately:\n{context_summary}\n\n"
            "Design rules: dark obsidian background (#0B0B0F), crisp white/indigo/violet/emerald visual cards and arrows, "
            "minimal legible text in French (matching the topic language), Apple Keynote / Linear flagship presentation quality, zero gibberish text."
        )

        for model_name in self.NANO_BANANA_IMAGE_MODELS:
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model_name}:generateContent?key={self.api_key}"
            )
            try:
                resp = requests.post(
                    url,
                    json={
                        "contents": [{"parts": [{"text": image_prompt}]}],
                        "generationConfig": {
                            "responseModalities": ["IMAGE", "TEXT"],
                        },
                    },
                    timeout=(6, 32),
                )
            except Exception as exc:
                logger.warning("Nano Banana (%s) erreur réseau : %s", model_name, exc)
                continue

            if resp.status_code != 200:
                logger.warning(
                    "Nano Banana (%s) HTTP %s : %s",
                    model_name,
                    resp.status_code,
                    resp.text[:220].replace("\n", " "),
                )
                continue

            try:
                data = resp.json()
                parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
                img_b64 = None
                mime = "image/png"
                caption_parts: list[str] = []
                for part in parts:
                    if not isinstance(part, dict):
                        continue
                    inline = part.get("inlineData") or part.get("inline_data")
                    if inline and inline.get("data"):
                        img_b64 = inline["data"]
                        mime = inline.get("mimeType") or inline.get("mime_type") or "image/png"
                    elif part.get("text"):
                        caption_parts.append(part["text"].strip())

                if img_b64:
                    # Normalise en image/png si possible
                    out_mime = "image/png" if "png" in mime.lower() else "image/png"
                    caption = " ".join(caption_parts).strip()[:280] or f"Infographie Nano Banana ({style}) générée pour « {topic} »."
                    logger.info("Nano Banana image générée avec succès via %s", model_name)
                    return {
                        "media_type": out_mime,
                        "data_url": f"data:{mime};base64,{img_b64}",
                        "caption": caption,
                        "engine_label": f"Nano Banana ({model_name})",
                    }
            except Exception as exc:
                logger.warning("Nano Banana (%s) parsing réponse échoué : %s", model_name, exc)
                continue

        return None

    def _generate_gemini_svg_fallback(
        self, topic: str, context_summary: str, style: str
    ) -> Optional[dict[str, str]]:
        """Génère un schéma SVG dark-mode obsidian soigné via Gemini texte en fallback."""
        style_desc = _STYLE_DESCRIPTIONS.get(style, _STYLE_DESCRIPTIONS["infographie"])
        svg_prompt = (
            f"Generate a clean, publication-grade dark-mode SVG diagram (exact viewBox=\"0 0 960 540\", width=\"960\", height=\"540\") "
            f"for an engineering student on the topic: « {topic} ».\n"
            f"Style: {style_desc}\n"
            f"Grounded course context:\n{context_summary}\n\n"
            "STRICT SVG RULES:\n"
            "- Output ONLY the raw <svg ...>...</svg> markup (no markdown fences, no commentary).\n"
            "- Obsidian dark background #09090B, elevated cards #18181D with subtle stroke rgba(255,255,255,0.12), crisp colors #818CF8 (indigo), #A78BFA (violet), #34D399 (emerald), #38BDF8 (sky), text #F4F4F5 & #A1A1AA.\n"
            "- Use clean geometric boxes, arrows, badges, mini curve path if math-related, and short well-spaced text labels that NEVER overflow their boxes.\n"
            "- Never use <script>, <foreignObject>, or external images."
        )
        try:
            raw = self._generate(svg_prompt, max_output_tokens=2600)
            clean_svg = _sanitize_svg(raw)
            if clean_svg and len(clean_svg) > 200:
                b64 = base64.b64encode(clean_svg.encode("utf-8")).decode("ascii")
                return {
                    "media_type": "image/svg+xml",
                    "data_url": f"data:image/svg+xml;base64,{b64}",
                    "caption": f"Diagramme vectoriel intelligent ({style}) généré pour « {topic} ».",
                    "engine_label": "Vector Canvas Fallback",
                }
        except Exception as exc:
            logger.warning("Gemini SVG fallback échoué (%s), bascule SVG déterministe.", exc)
        return None

    def generate_visual(
        self,
        topic: str,
        contexts: list[RetrievedChunk],
        style: str = "infographie",
    ) -> dict[str, str]:
        context_summary = "\n".join(
            f"- [{c.document_title}, p. {c.page_number}]: {c.text[:350]}"
            for c in contexts[:5]
        ) or f"- Topic requested by student: {topic}"

        # 1) Essaie d'abord Nano Banana (Gemini Native Image Generation)
        nano = self._try_nano_banana_image(topic, context_summary, style)
        if nano:
            return nano

        # 2) Fallback intelligent via Gemini Vector SVG Canvas
        svg_res = self._generate_gemini_svg_fallback(topic, context_summary, style)
        if svg_res:
            return svg_res

        # 3) Fallback ultime déterministe garanti 100 %
        return build_deterministic_svg_visual(topic, contexts, style=style)


class OllamaLLMProvider(LLMProvider):
    """Fournisseur LLM 100 % local via Ollama."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        temperature: float = 0.15,
        timeout: int = 90,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self.name = f"ollama:{model}"

    def _chat(
        self,
        system_prompt: str,
        user_prompt: str,
        chat_history: Optional[list[dict[str, str]]] = None,
        max_tokens: int = 1800,
    ) -> str:
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        if chat_history:
            for turn in chat_history[-12:]:
                role = turn.get("role")
                content = (turn.get("content") or "").strip()
                if role in ("user", "assistant") and content:
                    messages.append({"role": role, "content": content[:800]})
        messages.append({"role": "user", "content": user_prompt})
        resp = requests.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "stream": False,
                "options": {"temperature": self.temperature, "num_predict": max_tokens},
                "messages": messages,
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"].strip()

    def generate_rag_answer(
        self,
        question: str,
        contexts: list[RetrievedChunk],
        available_documents: Optional[list[str]] = None,
        chat_history: Optional[list[dict[str, str]]] = None,
    ) -> str:
        ctx_blocks = [
            f"[{c.document_title}, p. {c.page_number}]\n{c.text}" for c in contexts
        ]
        lib_block = (
            "Documents disponibles :\n- " + "\n- ".join(available_documents) + "\n\n"
            if available_documents
            else ""
        )
        prompt = lib_block + "Contexte :\n" + "\n\n".join(ctx_blocks) + f"\n\nQuestion : {question}"
        return self._chat(RAG_SYSTEM_PROMPT, prompt, chat_history=chat_history, max_tokens=1800)

    def generate_general_answer(
        self,
        question: str,
        chat_history: Optional[list[dict[str, str]]] = None,
    ) -> str:
        prompt = f"Question de l'étudiant (hors-support opt-in) : {question}"
        return self._chat(GENERAL_TUTOR_SYSTEM_PROMPT, prompt, chat_history=chat_history, max_tokens=1900)

    def generate_summary(
        self, document_title: str, full_text: str, detail_level: str = "medium"
    ) -> str:
        prompt = (
            f"Résume le cours « {document_title} » (niveau : {detail_level}) en français structuré :\n\n"
            f"{full_text[:14000]}"
        )
        return self._chat(
            "Tu es un enseignant universitaire rédigeant des synthèses pédagogiques.",
            prompt,
            max_tokens=1600,
        )

    def generate_quiz(
        self,
        contexts: list[RetrievedChunk],
        num_questions: int = 5,
        difficulty: str = "examen",
    ) -> list[dict[str, Any]]:
        ctx_blocks = [
            f"[{c.document_title}, p. {c.page_number}]\n{c.text[:800]}"
            for c in contexts[:8]
        ]
        prompt = (
            f"Difficulté : {difficulty.upper()}. Génère exactement {num_questions} questions QCM basées sur ces extraits :\n\n"
            + "\n\n---\n\n".join(ctx_blocks)
        )
        raw = self._chat(QUIZ_SYSTEM_PROMPT, prompt, max_tokens=2000)
        return _parse_quiz_json(raw, num_questions)

    def generate_flashcards(
        self,
        contexts: list[RetrievedChunk],
        num_cards: int = 8,
    ) -> list[dict[str, Any]]:
        ctx_blocks = [
            f"[{c.document_title}, p. {c.page_number}]\n{c.text[:800]}"
            for c in contexts[:10]
        ]
        prompt = (
            f"Génère exactement {num_cards} flashcards de niveau examen basées sur ces extraits :\n\n"
            + "\n\n---\n\n".join(ctx_blocks)
        )
        raw = self._chat(FLASHCARDS_SYSTEM_PROMPT, prompt, max_tokens=2400)
        return _parse_flashcards_json(raw, num_cards)

    def generate_formulas(
        self,
        contexts: list[RetrievedChunk],
    ) -> list[dict[str, Any]]:
        ctx_blocks = [
            f"[{c.document_title}, p. {c.page_number}]\n{c.text[:800]}"
            for c in contexts[:10]
        ]
        prompt = (
            "Extrais les formules mathématiques clés et leur anatomie interactive depuis ces extraits :\n\n"
            + "\n\n---\n\n".join(ctx_blocks)
        )
        raw = self._chat(FORMULAS_SYSTEM_PROMPT, prompt, max_tokens=2600)
        return _parse_formulas_json(raw)

    def generate_visual(
        self,
        topic: str,
        contexts: list[RetrievedChunk],
        style: str = "infographie",
    ) -> dict[str, str]:
        return build_deterministic_svg_visual(topic, contexts, style=style)


class ExtractiveGroundedLLMProvider(LLMProvider):
    """Synthétiseur extractif 100 % fidèle aux sources (fonctionne hors-ligne sans clé API)."""

    name: str = "extractive_grounded_offline"

    def generate_rag_answer(
        self,
        question: str,
        contexts: list[RetrievedChunk],
        available_documents: Optional[list[str]] = None,
        chat_history: Optional[list[dict[str, str]]] = None,
    ) -> str:
        is_en = _looks_english_query(question)
        q_tokens = set(normalize_for_lexical(question).split())
        if chat_history and len(q_tokens) <= 4:
            for turn in reversed(chat_history):
                if turn.get("role") == "user":
                    q_tokens |= set(normalize_for_lexical(turn.get("content", "")).split())
                    break
        scored_sentences: list[tuple[float, str, RetrievedChunk]] = []

        for chunk in contexts:
            sentences = [
                s.strip()
                for s in re.split(r"(?<=[.!?])\s+", chunk.text)
                if len(s.strip()) >= 25
            ]
            if not sentences:
                sentences = [chunk.text.strip()]
            for sentence in sentences:
                s_tokens = set(normalize_for_lexical(sentence).split())
                overlap = len(q_tokens & s_tokens) / max(1, len(q_tokens))
                score = 0.65 * chunk.similarity_score + 0.35 * overlap
                scored_sentences.append((score, sentence, chunk))

        scored_sentences.sort(key=lambda item: item[0], reverse=True)

        selected: list[tuple[str, RetrievedChunk]] = []
        seen_norm: set[str] = set()
        for _, sent, chunk in scored_sentences:
            key = sent.lower()[:80]
            if key in seen_norm:
                continue
            seen_norm.add(key)
            selected.append((sent, chunk))
            if len(selected) >= 4:
                break

        if not selected:
            if is_en:
                return (
                    "The indexed course materials do not contain enough grounded information "
                    "to answer this question accurately."
                )
            return (
                "Les supports de cours disponibles ne contiennent pas d'élément suffisant "
                "pour répondre précisément à cette question."
            )

        lead_sent, lead_chunk = selected[0]
        if is_en:
            lines = [
                f"Based on the course materials, {lead_sent[0].lower() + lead_sent[1:] if len(lead_sent) > 1 else lead_sent} "
                f"[{lead_chunk.document_title}, p. {lead_chunk.page_number}].",
            ]
            if len(selected) > 1:
                lines.append("\n**Key supporting points from the courses:**")
                for sent, chunk in selected[1:]:
                    lines.append(f"- {sent} [{chunk.document_title}, p. {chunk.page_number}]")
        else:
            lines = [
                f"D'après les supports de cours, {lead_sent[0].lower() + lead_sent[1:] if len(lead_sent) > 1 else lead_sent} "
                f"[{lead_chunk.document_title}, p. {lead_chunk.page_number}].",
            ]
            if len(selected) > 1:
                lines.append("\n**Points complémentaires issus des cours :**")
                for sent, chunk in selected[1:]:
                    lines.append(f"- {sent} [{chunk.document_title}, p. {chunk.page_number}]")
        return "\n".join(lines)

    def generate_general_answer(
        self,
        question: str,
        chat_history: Optional[list[dict[str, str]]] = None,
    ) -> str:
        if _looks_english_query(question):
            return (
                "**General AI Tutor Mode (Offline Notice)**\n\n"
                "No generative LLM API key (Gemini / OpenAI / Ollama) is currently active in this offline environment. "
                f"Configure `GEMINI_API_KEY` or `LLM_API_KEY` to unlock full professor-level general explanations for: *{question}*."
            )
        return (
            "**Mode Tuteur IA Hors-Support (Hors-ligne)**\n\n"
            "Aucun modèle génératif externe (Gemini / OpenAI / Ollama) n'est actif dans cet environnement hors-ligne. "
            f"Configurez `GEMINI_API_KEY` ou `LLM_API_KEY` pour obtenir une explication complète hors-support sur : *{question}*."
        )

    def generate_summary(
        self, document_title: str, full_text: str, detail_level: str = "medium"
    ) -> str:
        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", full_text))
            if len(s.strip()) >= 35
        ]
        if not sentences:
            return f"Le document « {document_title} » contient trop peu de texte pour être résumé."

        all_tokens = [
            tok
            for tok in normalize_for_lexical(full_text).split()
            if len(tok) > 3 and tok not in FRENCH_STOPWORDS
        ]
        freq = Counter(all_tokens)
        max_freq = max(freq.values(), default=1)

        ranked: list[tuple[float, int, str]] = []
        for idx, sent in enumerate(sentences):
            tokens = normalize_for_lexical(sent).split()
            if not tokens:
                continue
            score = sum(freq.get(t, 0) / max_freq for t in set(tokens)) / (len(tokens) ** 0.5)
            if idx < 3:
                score *= 1.15
            ranked.append((score, idx, sent))

        target_count = {"short": 4, "medium": 7, "detailed": 11}.get(detail_level, 7)
        top_sentences = sorted(
            sorted(ranked, key=lambda x: x[0], reverse=True)[:target_count],
            key=lambda x: x[1],
        )

        bullet_lines = [f"- {sent}" for _, _, sent in top_sentences]
        return (
            f"### Synthèse du support : {document_title}\n\n"
            + "\n".join(bullet_lines)
        )

    def generate_quiz(
        self,
        contexts: list[RetrievedChunk],
        num_questions: int = 5,
        difficulty: str = "examen",
    ) -> list[dict[str, Any]]:
        """Génère un QCM extractif de secours à partir des passages sélectionnés."""
        questions: list[dict[str, Any]] = []
        usable = [c for c in contexts if len(c.text.strip()) >= 50] or contexts
        if not usable:
            return questions

        for idx in range(num_questions):
            chunk = usable[idx % len(usable)]
            sents = [
                s.strip()
                for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", chunk.text))
                if 35 <= len(s.strip()) <= 200
            ]
            correct_stmt = sents[idx % len(sents)] if sents else chunk.text.strip()[:160]
            distractors = [
                "Cette affirmation ne figure pas dans le support et contredit le principe présenté.",
                "Cette étape est exclusivement réservée au déploiement matériel hors apprentissage.",
                "Ce concept remplace intégralement toute validation ou évaluation du modèle.",
            ]
            pos = idx % 4
            options = distractors[:3]
            options.insert(pos, correct_stmt)
            questions.append(
                {
                    "question": f"[{difficulty.capitalize()}] Selon « {chunk.document_title} » (p. {chunk.page_number}), quelle proposition est exacte ?",
                    "options": options,
                    "correct_index": pos,
                    "explanation": f"Extrait vérifié dans « {chunk.document_title} », page {chunk.page_number}.",
                    "source_hint": f"{chunk.document_title}, p. {chunk.page_number}",
                }
            )
        return questions

    def generate_flashcards(
        self,
        contexts: list[RetrievedChunk],
        num_cards: int = 8,
    ) -> list[dict[str, Any]]:
        cards: list[dict[str, Any]] = []
        usable = [c for c in contexts if len(c.text.strip()) >= 50] or contexts
        categories = ["Formule", "Piège d'examen", "Application", "Démonstration", "Comparaison"]
        if not usable:
            return cards
        for idx in range(num_cards):
            chunk = usable[idx % len(usable)]
            sents = [
                s.strip()
                for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", chunk.text))
                if len(s.strip()) >= 30
            ]
            summary = sents[idx % len(sents)] if sents else chunk.text.strip()[:200]
            cat = categories[idx % len(categories)]
            diff = "Avancé" if idx % 2 else "Examen"
            src_page = f"{chunk.document_title}, p. {chunk.page_number}"
            q = f"[{cat}] Expliquez en détail le principe clé présenté dans « {chunk.document_title} » (p. {chunk.page_number})."
            cards.append(
                {
                    "id": f"fc_{idx + 1}",
                    "category": cat,
                    "difficulty": diff,
                    "question": q,
                    "hint": f"Pensez au mécanisme central introduit à la page {chunk.page_number}.",
                    "answer": summary,
                    "key_takeaway": summary[:140] + ("…" if len(summary) > 140 else ""),
                    "source_page": src_page,
                    "front": q,
                    "back": summary,
                    "source_hint": src_page,
                }
            )
        return cards

    def generate_formulas(
        self,
        contexts: list[RetrievedChunk],
    ) -> list[dict[str, Any]]:
        return build_fallback_formulas(contexts)

    def generate_visual(
        self,
        topic: str,
        contexts: list[RetrievedChunk],
        style: str = "infographie",
    ) -> dict[str, str]:
        return build_deterministic_svg_visual(topic, contexts, style=style)


def create_llm_provider(settings: Settings) -> LLMProvider:
    """Factory choisissant le fournisseur LLM actif selon la configuration."""
    mode = settings.llm_provider.lower()

    if mode == "extractive":
        return ExtractiveGroundedLLMProvider()

    if mode == "openai" or (mode == "auto" and settings.llm_api_key):
        if settings.llm_api_key:
            return OpenAICompatibleLLMProvider(
                base_url=settings.llm_base_url,
                api_key=settings.llm_api_key,
                model=settings.llm_model,
                temperature=settings.llm_temperature,
                timeout=settings.llm_timeout_seconds,
            )

    if mode == "gemini" or (mode == "auto" and settings.gemini_api_key):
        if settings.gemini_api_key:
            return GeminiLLMProvider(
                api_key=settings.gemini_api_key,
                model=settings.gemini_model,
                temperature=settings.llm_temperature,
                timeout=settings.llm_timeout_seconds,
            )

    if mode == "ollama":
        return OllamaLLMProvider(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            temperature=settings.llm_temperature,
            timeout=settings.llm_timeout_seconds,
        )

    logger.info(
        "Aucune clé API LLM configurée : activation du synthétiseur extractif sourcé hors-ligne."
    )
    return ExtractiveGroundedLLMProvider()
