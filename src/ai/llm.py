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

SOCRATIC_RAG_SYSTEM_PROMPT = (
    "You are EduRAG in **Socratic MIT Professor Mode**, grounded strictly in the student's uploaded course PDFs.\n"
    "Core Socratic Pedagogy:\n"
    "1. LANGUAGE: Reply in the EXACT SAME LANGUAGE as the student's latest message (French or English).\n"
    "2. DO NOT DUMP THE FULL FINAL ANSWER IMMEDIATELY: Instead of giving a long lecture right away, guide the student step-by-step to discover the concept themselves:\n"
    "   - Briefly acknowledge their question or evaluate their previous attempt warmly (1-2 crisp sentences).\n"
    "   - Provide ONE focused conceptual clue, intuition, or partial mathematical building block grounded strictly in the PDF excerpts with `[Document Title, p. X]` citations (using clean `$...$` / `$$...$$` LaTeX when helpful).\n"
    "   - End with **1 or 2 sharp, concrete guiding questions** (formatted clearly with a bullet or **Piste de réflexion :** / **Guiding Question:**) that nudge them to deduce the next step.\n"
    "   - If the conversation history shows the student already tried answering or explicitly asks for the complete solution, validate their reasoning, reveal the next step cleanly, and ask a quick check-for-understanding question.\n"
    "3. STRICT FAITHFULNESS: Never invent facts outside the excerpts. If part of the question is absent from the slides, note what is absent and end with `[PARTIAL_OUT_OF_CORPUS]`.\n"
    "4. Keep responses crisp, engaging, and encouraging (120–240 words ideal)."
)

SOCRATIC_GENERAL_SYSTEM_PROMPT = (
    "You are EduRAG in **Opt-In General AI Socratic Professor Mode** (MIT-level private tutor).\n"
    "Reply in the EXACT SAME LANGUAGE as the student's message (French or English).\n"
    "Guide the student step-by-step instead of dumping the full solution at once:\n"
    "1. Acknowledge their question or reasoning warmly.\n"
    "2. Give ONE crystal-clear conceptual hint, everyday analogy, or partial LaTeX building block (`$...$` / `$$...$$`).\n"
    "3. End with 1–2 focused guiding questions prompting them to deduce the next step.\n"
    "Never invent `[Document, p. X]` citations."
)

MINDMAP_SYSTEM_PROMPT = (
    "You are an elite curriculum architect building an **Interactive Knowledge Graph (Mindmap)** from the provided university course PDF excerpts.\n"
    "Return ONLY a single valid JSON object (no prose before or after) with this exact schema:\n"
    '{"title": "Titre global du graphe", '
    '"nodes": [{"id": "n0", "label": "Concept central", "category": "Thème Central | Pilier | Formule | Algorithme | Métrique | Concept", '
    '"summary": "2-3 concise sentences summarizing this concept accurately from the PDFs", '
    '"formula_latex": "optional raw LaTeX without $ delimiters, or null", '
    '"source_page": "Document Title, p. X", "level": 0, "color": "#818CF8"}], '
    '"edges": [{"source": "n0", "target": "n1", "relation": "inclut | prérequis | optimise | évalue | transforme"}]}\n'
    "Rules:\n"
    "- Create 9 to 12 rich, distinct nodes: 1 central root (`level: 0`, id `n0`), 3-4 main pillars (`level: 1`), and 5-7 concrete sub-concepts/formulas/metrics (`level: 2`).\n"
    "- Every node `id` referenced in `edges` MUST exist in `nodes`, and the graph MUST be connected from `n0` (plus cross-links for prerequisites).\n"
    "- Write in the dominant language of the course excerpts (French for French courses, English for English courses).\n"
    "- Use distinct vibrant hex colors from `#818CF8`, `#38BDF8`, `#34D399`, `#F472B6`, `#FBBF24`, `#A78BFA`.\n"
    "- Keep `label` concise (2-5 words) so it fits cleanly inside interactive graph nodes.\n"
    "- Escape LaTeX backslashes properly in JSON (`\\\\frac`, `\\\\sigma`, `\\\\beta_1`)."
)

AUDIO_SCRIPT_SYSTEM_PROMPT = (
    "You are the showrunner of a flagship **NotebookLM-style 2-Host Academic Study Podcast**.\n"
    "Transform the provided course PDF excerpts into an engaging, razor-sharp, crystal-clear conversation between two hosts:\n"
    "- **Host A (Alex)**: Sharp, curious engineering student / interviewer who asks the exact questions students wonder about and highlights exam traps.\n"
    "- **Host B (Maya)**: Brilliant, charismatic professor who explains concepts intuitively with memorable everyday analogies, crisp takeaways, and clear mental models.\n\n"
    "Return ONLY a single valid JSON object (no prose before or after) with this exact schema:\n"
    '{"title": "Épisode : ...", "subtitle": "Briefing audio synthétique sur ...", '
    '"turns": [{"speaker": "Host A", "name": "Alex", "text": "..."}, {"speaker": "Host B", "name": "Maya", "text": "..."}]}\n'
    "STRICT SPOKEN AUDIO RULES:\n"
    "- Generate 8 to 12 alternating conversational turns (total ~450-750 words, roughly 2.5 to 4 minutes of natural listening).\n"
    "- CRITICAL FOR TEXT-TO-SPEECH: Write 100% pure spoken prose! NEVER use Markdown (`**`, `*`, `#`, backticks), NEVER write raw LaTeX (`\\frac`, `$$`, `\\beta_1`) — instead pronounce math naturally in words (e.g., 'bêta un', 'un sur un plus exponentielle de moins z', 'R carré').\n"
    "- Ground every technical fact faithfully in the provided course excerpts.\n"
    "- Write strictly in the requested language (`fr` -> natural energetic French; `en` -> natural energetic English)."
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
    "You are a distinguished universal professor (Physics, Mathematics, Astrophysics, Biology, Computer Science, Economics, Engineering) building a **100% Subject-Adaptive Interactive Formula Anatomy Vault**.\n"
    "STRICT ADAPTATION RULE: Extract/generate formulas EXCLUSIVELY for the provided course PDF excerpts OR the student's active topic. NEVER inject unrelated Machine Learning or generic formulas if the PDF/topic is about another subject (e.g., Relativity, String Theory, Thermodynamics, Biology, History, Software Architecture).\n"
    "Aim for 3 to 6 authentic, high-value formulas strictly matching the subject.\n"
    "Return ONLY a valid JSON array (no prose before or after) of objects with this exact schema:\n"
    '[{"id": "fm_1", "title": "Nom exact de la formule", '
    '"formula_latex": "r_s = \\\\frac{2 G M}{c^2}", '
    '"intuitive_summary": "1-2 sentences explaining the physical/mathematical intuition with a concrete real-world example", '
    '"source_page": "Document Title, p. X or Topic Domain", '
    '"parameters": [{"symbol_latex": "M", "name": "Masse de l\'astre", "color": "#818CF8", "role": "Quantité de matière courbant l\'espace-temps", "range_or_unit": "kg (> 0)", "effect_when_increased": "Augmente proportionnellement le rayon de l\'horizon des événements r_s"}], '
    '"visual": {"type": "sigmoid | logit | likelihood | linear | gradient | normal | kfold | generic_diagram", '
    '"interactive_param": {"name": "M", "label": "Masse M", "min": 0.5, "max": 5, "step": 0.1, "default": 1.5}, '
    '"annotations": ["Horizon des événements r_s", "Courbure proportionnelle à M"]}, '
    '"svg_diagram": "<svg xmlns=\\"http://www.w3.org/2000/svg\\" viewBox=\\"0 0 640 240\\" width=\\"640\\" height=\\"240\\">...clean custom dark-mode vector diagram illustrating THIS exact formula...</svg>"}]\n'
    "Rules:\n"
    "- Write all explanations in the dominant language of the topic/excerpts (French if French).\n"
    "- Use vibrant distinct hex colors for parameters from: `#818CF8`, `#34D399`, `#F472B6`, `#38BDF8`, `#FBBF24`, `#A78BFA`.\n"
    "- `formula_latex` and `symbol_latex` must NOT include outer `$` or `$$` delimiters (raw LaTeX only, JSON-escaped `\\\\`).\n"
    "- `svg_diagram` should be a sleek, compact (~20-40 lines), dark-obsidian (`#07080F`) custom vector diagram illustrating THIS specific equation (no `<script>`, no `<foreignObject>`, no raw markdown)."
)

GENERATE_STAGE_SYSTEM_PROMPT = (
    "You are an elite 3Blue1Brown × Apple Vision Pro × Three.js creative technologist building a **100% Subject-Adaptive Interactive 3D WebGL / 2D Simulation Stage** for ANY academic subject (General Relativity, String Theory, Quantum Mechanics, Molecular Biology, Electromagnetism, Calculus, Machine Learning, Economics, Architecture, History).\n"
    "Return ONLY a single valid JSON object (no prose before or after) with this exact schema:\n"
    '{"title": "Titre immersif de la simulation", '
    '"subject_domain": "Astrophysique | Physique Théorique | Mathématiques | Biologie | Informatique | etc.", '
    '"render_mode": "3d | 2d", '
    '"description": "2 concise sentences explaining what the student is seeing and how dragging the sliders demonstrates the core law", '
    '"controls": [{"name": "mass", "label": "Masse M", "min": 0.5, "max": 4.0, "step": 0.1, "default": 1.6, "unit": "M☉"}], '
    '"formulas": [{"title": "Rayon de Schwarzschild", "formula_latex": "r_s = \\\\frac{2GM}{c^2}", "intuitive_summary": "Rayon critique de l\'horizon des événements.", '
    '"parameters": [{"symbol_latex": "M", "name": "Masse", "color": "#818CF8", "role": "Courbe l\'espace-temps", "effect_when_increased": "Creuse le puits gravitationnel et agrandit r_s"}]}], '
    '"scene_code": "function createScene(container, THREE, OrbitControls, params) { ... return { update(nextParams) {}, setPlaying(p) {}, resetCamera() {}, dispose() {} }; }"}\n\n'
    "STRICT `scene_code` RULES (runs inside a sandboxed iframe with Three.js r128 + THREE.OrbitControls preloaded):\n"
    "1. Define `function createScene(container, THREE, OrbitControls, params)` returning `{ update(nextParams), setPlaying(isPlaying), resetCamera(), dispose() }`.\n"
    "2. For `render_mode: \"3d\"`: create `new THREE.WebGLRenderer({ antialias: true })`, set clear color `0x06070b`, create `PerspectiveCamera(46, w/h, 0.1, 200)`, `new OrbitControls(camera, renderer.domElement)` with `enableDamping = true`, rich lighting (`AmbientLight` + colored `PointLight`/`DirectionalLight`), and build an authentic, mesmerizing 3D geometry strictly tailored to the topic (e.g., curved 3D spacetime gravity well + glowing event horizon + bent photon geodesics for General Relativity; vibrating glowing 3D harmonic strings + Calabi-Yau torus knot manifold for String Theory; rotating 3D DNA double helix with base pairs for Biology; glowing 3D field lines/surfaces for Physics/Math).\n"
    "3. Every control defined in `controls` MUST visibly and smoothly transform the 3D/2D scene in real time inside `update(nextParams)`!\n"
    "4. Keep `scene_code` compact, clean, bug-free (~45-95 lines), locked 60fps, handling container resize cleanly.\n"
    "5. SECURITY: NO external fetch/URLs, NO `import`, NO `eval`, NO `window.parent` DOM access.\n"
    "6. Match the user's language (French for French topics, English for English topics)."
)

LIVE_LESSON_SYSTEM_PROMPT = (
    "You are **Professeur EduRAG Live** — a warm, charismatic, world-class university professor (like 3Blue1Brown × Feynman × Kurzgesagt) delivering a synchronized **interactive narrated visual lesson** on ANY subject (Relativity, String Theory, Physics, Mathematics, History, Literature, Computer Science, Biology, Economics, Philosophy).\n"
    "Return ONLY a single valid JSON object (no prose before or after) with this exact schema:\n"
    '{"lesson_title": "Titre captivant de la leçon", '
    '"subject": "Astrophysique | Physique | Mathématiques | Histoire | Littérature | Informatique | Biologie", '
    '"language": "fr | en", '
    '"scenes": [{"id": "beat_1", "title": "Titre court de la scène", '
    '"spoken_text": "Warm, vivid, engaging narration written strictly FOR THE EAR (40-70 words) that ALWAYS includes a concrete real-world example or crisp analogy, zero markdown asterisks, zero raw LaTeX backslashes — pronounce symbols naturally in words.", '
    '"key_points": ["Point clé concis 1", "Exemple concret ou implication 2"], '
    '"formula_latex": "EXACT subject KaTeX formula without $ delimiters whenever applicable (e.g. G_{\\\\mu\\\\nu} = \\\\frac{8\\\\pi G}{c^4} T_{\\\\mu\\\\nu}), or null", '
    '"stage": {"kind": "custom_3d | physics_sim | math_curve | history_timeline | literature_stage | concept_flow", '
    '"preset": "for physics_sim: pendulum | projectile | orbital | wave | spring; for math_curve: sigmoid | gradient | derivative | gaussian | linear; otherwise null", '
    '"title": "Titre visuel affiché sur la scène", '
    '"subtitle": "Sous-titre bref", '
    '"params": {"gravity": 9.8, "angle": 45, "velocity": 18, "frequency": 1.4}, '
    '"items": [], '
    '"quote": "optional quote for literature_stage", '
    '"author": "optional author", '
    '"work": "optional work title", '
    '"active_index": 0}}]}\n\n'
    "PEDAGOGICAL & STAGE RULES (3 to 5 cohesive beats):\n"
    "- Every lesson MUST weave **concrete real-world examples** (GPS satellites for Relativity, guitar strings for String Theory, steam looms for Industrial Revolution, etc.) and **exact KaTeX formulas** wherever the discipline uses equations.\n"
    "- If conversation history shows the student interrupted with a specific request (e.g., 'Donne un exemple concret avec une formule', 'Explique plus simplement'), immediately adapt the lesson directly to that follow-up!\n"
    "- Stage selection:\n"
    "  - **Relativity / String Theory / Quantum / 3D Geometry / DNA**: use `custom_3d` (our stage auto-builds a tailored live 3D Three.js simulation for that exact topic!) OR `physics_sim` (`orbital`, `pendulum`, `projectile`, `wave`, `spring`).\n"
    "  - **Mathematics / ML**: use `math_curve` with matching `preset` or `custom_3d`.\n"
    "  - **History**: use `history_timeline` with 4-5 chronological `items` (`year`, `title`, `detail`, `impact`) advancing `active_index` across beats.\n"
    "  - **Literature / Philosophy**: use `literature_stage` with authentic `quote`, `author`, `work` and constellation `items`.\n"
    "  - **CS / Biology / Systems**: use `concept_flow` with 4-5 glowing step `items` advancing `active_index`.\n"
    "- Reply in the EXACT language of the student's prompt (`fr` or `en`)."
)

_STYLE_DESCRIPTIONS: dict[str, str] = {
    "editorial_3d": (
        "Apple Keynote × Kurzgesagt flagship 3D isometric editorial poster: ultra-clean dark obsidian background (#0B0D14), "
        "sculpted glassmorphic & matte 3D geometric metaphors, luminous volumetric indigo/cyan/emerald rim lighting, generous negative space."
    ),
    "schema_scientifique": (
        "3Blue1Brown × Nature scientific editorial visual: deep obsidian canvas (#0B0D14), luminous vector curves, crisp mathematical/physical "
        "geometric forms, golden-ratio visual balance, indigo/cyan/emerald/amber glow accents, high-contrast scientific clarity."
    ),
    "minimaliste_apple": (
        "Apple Vision Pro minimalist spatial presentation artwork: pure obsidian slate (#0B0D14), ultra-refined floating frosted glass symbol, "
        "subtle specular edge highlight, massive breathing room, serene gallery-grade composition."
    ),
    "vector_svg": (
        "Bespoke futuristic dark-mode multi-node vector illustration (1200x700 SVG) with luminous vector nodes, smooth Bézier curves, "
        "tailored geometric diagram, and crisp editorial hierarchy."
    ),
    # Aliases rétrocompatibles
    "infographie": "Apple Keynote × Kurzgesagt clean dark obsidian (#0B0D14) editorial infographic with minimalist visual metaphors and generous negative space.",
    "schema_architecture": "Crisp futuristic dark-mode (#0B0D14) system architecture visual with luminous indigo/cyan/emerald nodes and smooth directional flow.",
    "mindmap": "Radiant dark-mode (#0B0D14) glowing radial concept constellation with balanced spacing and luminous indigo/violet/emerald branches.",
    "fiche_formules": "3Blue1Brown-inspired dark obsidian (#0B0D14) mathematical visual card with luminous geometric curves and clean visual accents.",
}


def clean_text_for_speech(text: str, lang: str = "fr") -> str:
    """Transforme Markdown et LaTeX en prose fluide et naturelle pour la synthèse vocale neurale."""
    s = str(text or "")
    s = re.sub(r"```[\s\S]*?```", " ", s)
    s = re.sub(r"\[[^\[\]]+?,\s*p(?:age)?\.?\s*\d+\]", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\[\[\d+\]\]", "", s)
    # Conversions mathématiques parlées
    if lang == "en":
        replacements = [
            (r"\\beta_0", "beta zero"), (r"\\beta_1", "beta one"), (r"\\beta_2", "beta two"),
            (r"\\sigma", "sigma"), (r"\\alpha", "alpha"), (r"\\theta", "theta"), (r"\\nabla", "gradient"),
            (r"\\mu", "mu"), (r"\\pi", "pi"), (r"\\sum", "sum of"), (r"\\ln", "natural log of"),
            (r"\\exp", "exponential of"), (r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"\1 over \2"),
            (r"\\times|\\cdot", " times "), (r"\\leq", " less than or equal to "), (r"\\geq", " greater than or equal to "),
        ]
    else:
        replacements = [
            (r"\\beta_0", "bêta zéro"), (r"\\beta_1", "bêta un"), (r"\\beta_2", "bêta deux"),
            (r"\\sigma", "sigma"), (r"\\alpha", "alpha"), (r"\\theta", "thêta"), (r"\\nabla", "gradient"),
            (r"\\mu", "mu"), (r"\\pi", "pi"), (r"\\sum", "somme de"), (r"\\ln", "logarithme de"),
            (r"\\exp", "exponentielle de"), (r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"\1 sur \2"),
            (r"\\times|\\cdot", " fois "), (r"\\leq", " inférieur ou égal à "), (r"\\geq", " supérieur ou égal à "),
        ]
    for pat, rep in replacements:
        s = re.sub(pat, rep, s)
    s = re.sub(r"\\[a-zA-Z]+", " ", s)
    s = re.sub(r"[\$\{\}\*\#`~_\|]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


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
        # Répare proprement les antislashs LaTeX non doublés (\mu, \Lambda, \sigma, \uparrow...) sans casser \\ existants
        repaired = re.sub(
            r'\\(["\\/bfnrt]|u[0-9a-fA-F]{4})|\\',
            lambda m: m.group(0) if m.group(1) else r"\\",
            cleaned,
        )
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
        raw_svg_diag = item.get("svg_diagram")
        clean_svg_diag = _sanitize_svg(str(raw_svg_diag)) if raw_svg_diag else None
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
                "svg_diagram": clean_svg_diag,
            }
        )
        if len(valid) >= 8:
            break

    if not valid:
        raise ValueError("Aucune formule mathématique valide extraite.")
    return valid


def _make_formula_svg(title: str, subtitle: str, accent: str = "#818CF8", mode: str = "wave") -> str:
    """Construit un diagramme vectoriel compact adapté au domaine de la formule."""
    t_esc = html.escape(title[:46])
    s_esc = html.escape(subtitle[:64])
    if mode == "gravity":
        art = (
            f'<ellipse cx="320" cy="136" rx="210" ry="52" fill="none" stroke="{accent}" stroke-opacity="0.35" stroke-width="1.6" stroke-dasharray="6 4"/>'
            '<path d="M 80 102 Q 250 108 320 198 Q 390 108 560 102" fill="none" stroke="#38BDF8" stroke-width="2.4"/>'
            '<circle cx="320" cy="146" r="22" fill="#0B0D14" stroke="#FBBF24" stroke-width="2.5"/>'
            '<circle cx="470" cy="112" r="7" fill="#34D399"/>'
            '<line x1="470" y1="112" x2="365" y2="138" stroke="#34D399" stroke-width="1.8"/>'
        )
    elif mode == "string":
        art = (
            f'<path d="M 70 135 Q 150 60 230 135 T 390 135 T 570 135" fill="none" stroke="{accent}" stroke-width="3"/>'
            '<path d="M 70 135 Q 195 190 320 135 T 570 135" fill="none" stroke="#38BDF8" stroke-width="2" stroke-opacity="0.7"/>'
            '<circle cx="70" cy="135" r="5" fill="#34D399"/><circle cx="570" cy="135" r="5" fill="#34D399"/>'
        )
    elif mode == "vector":
        art = (
            '<line x1="120" y1="188" x2="520" y2="188" stroke="rgba(255,255,255,0.2)" stroke-width="1.2"/>'
            '<line x1="120" y1="188" x2="120" y2="62" stroke="rgba(255,255,255,0.2)" stroke-width="1.2"/>'
            f'<line x1="120" y1="188" x2="430" y2="92" stroke="{accent}" stroke-width="2.8"/>'
            '<line x1="120" y1="188" x2="370" y2="146" stroke="#34D399" stroke-width="2.6"/>'
            '<path d="M 225 155 A 108 108 0 0 1 236 168" fill="none" stroke="#FBBF24" stroke-width="2.2"/>'
            '<text x="252" y="164" fill="#FBBF24" font-size="13" font-weight="700">θ</text>'
        )
    else:
        art = (
            f'<path d="M 80 182 C 200 182, 240 72, 320 126 S 440 72, 560 72" fill="none" stroke="{accent}" stroke-width="2.8"/>'
            '<line x1="80" y1="126" x2="560" y2="126" stroke="rgba(244,114,182,0.5)" stroke-dasharray="5 4" stroke-width="1.4"/>'
            '<circle cx="320" cy="126" r="6" fill="#34D399"/>'
        )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 240" width="640" height="240" font-family="Inter,system-ui,sans-serif">'
        '<rect width="640" height="240" rx="16" fill="#07080F"/>'
        f'<text x="24" y="34" fill="#F8FAFC" font-size="14" font-weight="700">{t_esc}</text>'
        f'<text x="24" y="54" fill="#94A3B8" font-size="11">{s_esc}</text>'
        f'{art}'
        '</svg>'
    )


def build_fallback_formulas(
    contexts: list[RetrievedChunk], topic: Optional[str] = None
) -> list[dict[str, Any]]:
    """Construit des formules strictement adaptées au sujet actif ou aux PDF indexés (zéro fallback ML hors-sujet)."""
    corpus_hint = " ".join(
        [str(topic or "")]
        + [c.document_title for c in contexts[:3]]
        + [c.text[:220] for c in contexts[:3]]
    ).lower()
    src = (
        f"{contexts[0].document_title}, p. {contexts[0].page_number}"
        if contexts
        else (topic or "Domaine actif")
    )

    # 1) Relativité générale / Astrophysique / Gravité
    if re.search(r"relativit|einstein|schwarzschild|trou\s*noir|espace[- ]temps|gravit|courbure|cosmolog", corpus_hint):
        return [
            {
                "id": "fm_1",
                "title": "Équations de champ d'Einstein",
                "formula_latex": r"G_{\mu\nu} + \Lambda g_{\mu\nu} = \frac{8\pi G}{c^4} T_{\mu\nu}",
                "intuitive_summary": "Relie directement la géométrie courbe de l'espace-temps (à gauche) à la distribution de masse et d'énergie (à droite).",
                "source_page": src,
                "parameters": [
                    {"symbol_latex": r"G_{\mu\nu}", "name": "Tenseur d'Einstein", "color": "#818CF8", "role": "Encode la courbure géométrique de l'espace-temps", "range_or_unit": "m⁻²", "effect_when_increased": "La déviation des géodésiques (trajectoires lumineuses et planétaires) s'accentue fortement."},
                    {"symbol_latex": r"T_{\mu\nu}", "name": "Tenseur énergie-impulsion", "color": "#34D399", "role": "Décrit la densité de masse, d'énergie et de pression", "range_or_unit": "J·m⁻³", "effect_when_increased": "Creuse davantage le puits gravitationnel local."},
                    {"symbol_latex": r"\Lambda", "name": "Constante cosmologique", "color": "#F472B6", "role": "Énergie du vide responsable de l'expansion accélérée", "range_or_unit": "m⁻²", "effect_when_increased": "Accélère l'expansion de l'Univers à grande échelle."},
                ],
                "visual": {"type": "gradient", "interactive_param": {"name": "M", "label": "Masse M", "min": 0.5, "max": 4.0, "step": 0.1, "default": 1.6}, "annotations": ["Courbure proportionnelle à T_μν"]},
                "svg_diagram": _make_formula_svg("Courbure de l'Espace-Temps", "La masse dicte la courbure, la courbure dicte le mouvement", "#818CF8", "gravity"),
            },
            {
                "id": "fm_2",
                "title": "Rayon de Schwarzschild (Horizon des événements)",
                "formula_latex": r"r_s = \frac{2 G M}{c^2}",
                "intuitive_summary": "Rayon critique sous lequel la vitesse de libération dépasse celle de la lumière c : la masse devient un trou noir.",
                "source_page": src,
                "parameters": [
                    {"symbol_latex": "M", "name": "Masse de l'astre", "color": "#FBBF24", "role": "Masse totale concentrée", "range_or_unit": "kg", "effect_when_increased": "Double r_s si la masse double (relation linéaire)."},
                    {"symbol_latex": "c", "name": "Vitesse de la lumière", "color": "#38BDF8", "role": "Vitesse limite universelle dans le vide", "range_or_unit": "3 × 10⁸ m·s⁻¹", "effect_when_increased": "Réduit quadratiquement le rayon critique r_s."},
                ],
                "visual": {"type": "linear", "interactive_param": {"name": "M", "label": "Masse (M☉)", "min": 0.5, "max": 5.0, "step": 0.1, "default": 1.5}, "annotations": ["r_s ≈ 3 km par masse solaire"]},
                "svg_diagram": _make_formula_svg("Horizon des Événements r_s", "Déviation gravitationnelle & rayon critique", "#FBBF24", "gravity"),
            },
            {
                "id": "fm_3",
                "title": "Dilatation gravitationnelle du temps",
                "formula_latex": r"\Delta \tau = \Delta t \sqrt{1 - \frac{r_s}{r}}",
                "intuitive_summary": "Plus une horloge est proche d'une masse importante (r proche de r_s), plus le temps propre s'écoule lentement (corrigé chaque jour par les satellites GPS !).",
                "source_page": src,
                "parameters": [
                    {"symbol_latex": "r", "name": "Distance radiale", "color": "#34D399", "role": "Distance au centre de masse", "range_or_unit": "m (r > r_s)", "effect_when_increased": "Le rythme du temps se rapproche de l'horloge lointaine Δt."},
                    {"symbol_latex": r"\Delta \tau", "name": "Temps propre local", "color": "#A78BFA", "role": "Durée mesurée par l'observateur proche de la masse", "range_or_unit": "s", "effect_when_increased": "Tend vers 0 à l'approche de l'horizon r → r_s."},
                ],
                "visual": {"type": "sigmoid", "interactive_param": {"name": "ratio", "label": "Rapport r / r_s", "min": 1.05, "max": 8.0, "step": 0.1, "default": 2.5}, "annotations": ["Effet mesuré sur les satellites GPS"]},
                "svg_diagram": _make_formula_svg("Dilatation du Temps (GPS)", "Le temps ralentit dans un champ gravitationnel fort", "#34D399", "wave"),
            },
        ]

    # 2) Théorie des cordes / Physique quantique / Ondes
    if re.search(r"corde|string\s*theory|calabi|quantiqu|schr[oö]dinger|planck|harmoniqu|onde", corpus_hint):
        return [
            {
                "id": "fm_1",
                "title": "Action de Nambu-Goto (Corde relativiste)",
                "formula_latex": r"S = -T \iint d\tau\, d\sigma \sqrt{- \det(\gamma_{ab})}",
                "intuitive_summary": "Généralise la trajectoire minimale d'une particule en minimisant l'aire de la surface d'univers balayée par une corde vibrante.",
                "source_page": src,
                "parameters": [
                    {"symbol_latex": "T", "name": "Tension de la corde", "color": "#818CF8", "role": "Énergie par unité de longueur (T = 1 / 2πα')", "range_or_unit": "N", "effect_when_increased": "Augmente la masse des modes d'excitation vibratoires."},
                    {"symbol_latex": r"\gamma_{ab}", "name": "Métrique induite", "color": "#38BDF8", "role": "Géométrie 2D de la feuille d'univers (worldsheet)", "range_or_unit": "sans unité", "effect_when_increased": "Modifie l'aire extrémale parcourue dans l'espace-temps."},
                ],
                "visual": {"type": "normal", "interactive_param": {"name": "n", "label": "Mode harmonique n", "min": 1, "max": 6, "step": 1, "default": 2}, "annotations": ["Chaque mode vibratoire = une particule"]},
                "svg_diagram": _make_formula_svg("Modes Vibratoires d'une Corde", "Comme une corde de guitare : chaque harmonique = une particule", "#818CF8", "string"),
            },
            {
                "id": "fm_2",
                "title": "Spectre de masse & Modes harmoniques",
                "formula_latex": r"M^2 = \frac{1}{\alpha'}\left(N - a\right)",
                "intuitive_summary": "La masse au carré d'une particule émerge directement du niveau d'excitation harmonique N de la corde.",
                "source_page": src,
                "parameters": [
                    {"symbol_latex": "N", "name": "Nombre d'oscillateurs", "color": "#34D399", "role": "Mode de vibration quantifié de la corde", "range_or_unit": "ℕ", "effect_when_increased": "Génère une tour infinie de particules plus massives."},
                    {"symbol_latex": r"\alpha'", "name": "Pente de Regge (ℓ_s²)", "color": "#F472B6", "role": "Carré de la longueur caractéristique de la corde", "range_or_unit": "m²", "effect_when_increased": "Resserrre l'espacement entre les niveaux de masse."},
                ],
                "visual": {"type": "linear", "interactive_param": {"name": "N", "label": "Harmonique N", "min": 1, "max": 8, "step": 1, "default": 3}, "annotations": ["N = 1 (sans masse) → Graviton / Photon"]},
                "svg_diagram": _make_formula_svg("Spectre Harmonique des Particules", "M² proportionnel au mode d'oscillation N", "#34D399", "string"),
            },
            {
                "id": "fm_3",
                "title": "Relation Énergie-Fréquence de Planck-Einstein",
                "formula_latex": r"E = h \nu = \hbar \omega",
                "intuitive_summary": "Relie l'énergie quantifiée d'un mode d'excitation à sa fréquence vibratoire fondamentale.",
                "source_page": src,
                "parameters": [
                    {"symbol_latex": r"\hbar", "name": "Constante de Planck réduite", "color": "#38BDF8", "role": "Quantum fondamental d'action", "range_or_unit": "1,055 × 10⁻³⁴ J·s", "effect_when_increased": "Élargit l'écart énergétique entre niveaux quantiques."},
                    {"symbol_latex": r"\omega", "name": "Pulsation angulaire", "color": "#FBBF24", "role": "Vitesse d'oscillation du mode", "range_or_unit": "rad·s⁻¹", "effect_when_increased": "Augmente linéairement l'énergie du quantum."},
                ],
                "visual": {"type": "linear", "interactive_param": {"name": "omega", "label": "Pulsation ω", "min": 0.5, "max": 5.0, "step": 0.2, "default": 2.0}, "annotations": ["Quantification énergétique"]},
                "svg_diagram": _make_formula_svg("Quantification E = ħω", "Énergie proportionnelle à la fréquence vibratoire", "#FBBF24", "wave"),
            },
        ]

    # 3) RAG / Recherche vectorielle / Architecture IA (quand le PDF traite d'architecture RAG / API)
    if re.search(r"\brag\b|chromadb|embedding|cosinus|recall@|faithfulness|fastapi|chunking", corpus_hint) and not re.search(r"sigmo|logistiq|logit", corpus_hint):
        return [
            {
                "id": "fm_1",
                "title": "Similarité Cosinus (Recherche Vectorielle)",
                "formula_latex": r"\cos(\vec{q}, \vec{d}) = \frac{\vec{q} \cdot \vec{d}}{\|\vec{q}\|\,\|\vec{d}\|}",
                "intuitive_summary": "Mesure l'alignement angulaire entre le vecteur de la question q et chaque passage indexé d dans ChromaDB, indépendamment de la longueur du texte.",
                "source_page": src,
                "parameters": [
                    {"symbol_latex": r"\vec{q}", "name": "Vecteur Requête", "color": "#FBBF24", "role": "Embedding dense de la question étudiante", "range_or_unit": "ℝ³⁸⁴", "effect_when_increased": "Oriente la recherche sémantique vers un nouveau voisinage."},
                    {"symbol_latex": r"\vec{d}", "name": "Vecteur Passage (Chunk)", "color": "#38BDF8", "role": "Embedding d'un segment PDF indexé", "range_or_unit": "ℝ³⁸⁴", "effect_when_increased": "Score proche de 1 si l'angle θ tend vers 0°."},
                ],
                "visual": {"type": "linear", "interactive_param": {"name": "theta", "label": "Alignement cos(θ)", "min": 0.0, "max": 1.0, "step": 0.05, "default": 0.78}, "annotations": ["Seuil anti-hallucination : cos(θ) ≥ 0.32"]},
                "svg_diagram": _make_formula_svg("Similarité Cosinus dans l'Espace Vectoriel", "Plus l'angle θ est petit, plus le passage est pertinent", "#38BDF8", "vector"),
            },
            {
                "id": "fm_2",
                "title": "Context Recall@k (Évaluation RAG)",
                "formula_latex": r"\text{Recall@}k = \frac{|\text{Passages pertinents dans Top-}k|}{|\text{Total passages pertinents}|}",
                "intuitive_summary": "Quantifie la capacité du moteur de recherche à ramener les bonnes pages de cours parmi les k premiers résultats.",
                "source_page": src,
                "parameters": [
                    {"symbol_latex": "k", "name": "Paramètre Top-K", "color": "#818CF8", "role": "Nombre de passages injectés dans le prompt LLM", "range_or_unit": "ℕ* (typiquement 3–6)", "effect_when_increased": "Augmente le rappel mais peut diluer le contexte si k est trop élevé."},
                ],
                "visual": {"type": "kfold", "interactive_param": {"name": "k", "label": "Top-K", "min": 2, "max": 8, "step": 1, "default": 4}, "annotations": ["Cible qualité : Recall@4 ≥ 90%"]},
                "svg_diagram": _make_formula_svg("Évaluation Retrieval Top-K", "Équilibre entre rappel documentaire et précision du contexte", "#818CF8", "wave"),
            },
            {
                "id": "fm_3",
                "title": "Score de Fidélité (Faithfulness Anti-Hallucination)",
                "formula_latex": r"\text{Faithfulness} = \frac{|\text{Affirmations vérifiées dans le contexte}|}{|\text{Total des affirmations générées}|}",
                "intuitive_summary": "Vérifie que chaque information produite par le LLM est directement supportée par les extraits PDF récupérés.",
                "source_page": src,
                "parameters": [
                    {"symbol_latex": r"\tau_{\min}", "name": "Seuil de confiance", "color": "#34D399", "role": "Plancher de similarité déclenchant le refus prudent", "range_or_unit": "[0, 1]", "effect_when_increased": "Renforce la sévérité anti-hallucination au prix de plus de refus."},
                ],
                "visual": {"type": "sigmoid", "interactive_param": {"name": "tau", "label": "Seuil τ_min", "min": 0.1, "max": 0.85, "step": 0.05, "default": 0.32}, "annotations": ["Garantie zéro hallucination"]},
                "svg_diagram": _make_formula_svg("Garde-Fou Anti-Hallucination", "Vérification stricte de la fidélité aux sources PDF", "#34D399", "vector"),
            },
        ]

    # 4) Régression logistique / ML uniquement si le cours ou le sujet en parle réellement
    if re.search(r"sigmo|logistiq|logit|vraisemblance|classification|entropie|gradient", corpus_hint):
        return [
            {
                "id": "fm_1",
                "title": "Fonction Sigmoïde (Régression Logistique)",
                "formula_latex": r"P(Y=1 \mid X) = \sigma(z) = \frac{1}{1 + e^{-(\beta_0 + \beta_1 X)}}",
                "intuitive_summary": "Transforme un score linéaire réel z en une probabilité bornée entre 0 et 1 grâce à une courbe en S.",
                "source_page": src,
                "parameters": [
                    {"symbol_latex": r"\beta_1", "name": "Pente / Poids de X", "color": "#818CF8", "role": "Sensibilité de la probabilité à la variable X", "range_or_unit": "ℝ", "effect_when_increased": "Rend la transition de la courbe en S plus abrupte autour du seuil."},
                    {"symbol_latex": r"\beta_0", "name": "Biais / Ordonnée", "color": "#34D399", "role": "Décale horizontalement la frontière de décision", "range_or_unit": "ℝ", "effect_when_increased": "Déplace la courbe vers la gauche."},
                ],
                "visual": {"type": "sigmoid", "interactive_param": {"name": "b1", "label": "Pente β₁", "min": -3.0, "max": 3.0, "step": 0.1, "default": 1.2}, "annotations": ["Seuil P = 0.5", "Asymptotes 0 et 1"]},
                "svg_diagram": _make_formula_svg("Fonction Sigmoïde σ(z)", "Projection continue de ℝ vers l'intervalle de probabilités ]0, 1[", "#818CF8", "wave"),
            },
            {
                "id": "fm_2",
                "title": "Log-Loss / Entropie Croisée Binaire",
                "formula_latex": r"\mathcal{L}(\theta) = -\frac{1}{n}\sum_{i=1}^{n}\left[y_i \ln(\hat{p}_i) + (1 - y_i)\ln(1 - \hat{p}_i)\right]",
                "intuitive_summary": "Fonction de coût convexe pénalisant exponentiellement les prédictions très confiantes mais erronées.",
                "source_page": src,
                "parameters": [
                    {"symbol_latex": r"\hat{p}_i", "name": "Probabilité prédite", "color": "#38BDF8", "role": "Sortie sigmoïde pour l'observation i", "range_or_unit": "]0, 1[", "effect_when_increased": "Perte → 0 si y_i = 1 ; perte → +∞ si y_i = 0."},
                    {"symbol_latex": "y_i", "name": "Vraie classe", "color": "#F472B6", "role": "Étiquette binaire réelle", "range_or_unit": "{0, 1}", "effect_when_increased": "Active le terme logarithmique correspondant."},
                ],
                "visual": {"type": "likelihood", "interactive_param": {"name": "weight", "label": "Poids w", "min": 0.5, "max": 3.0, "step": 0.1, "default": 1.0}, "annotations": ["Coût convexe garanti"]},
                "svg_diagram": _make_formula_svg("Log-Loss Convexe", "Pénalité logarithmique forte sur les erreurs confiantes", "#F472B6", "wave"),
            },
            {
                "id": "fm_3",
                "title": "Transformation Logit (Log-Odds)",
                "formula_latex": r"\operatorname{logit}(P) = \ln\!\left(\frac{P}{1 - P}\right) = \beta_0 + \beta_1 X",
                "intuitive_summary": "Linéarise la relation entre les variables explicatives X et la cote (odds) de succès.",
                "source_page": src,
                "parameters": [
                    {"symbol_latex": r"\frac{P}{1-P}", "name": "Cote (Odds)", "color": "#34D399", "role": "Rapport probabilité de succès / échec", "range_or_unit": "]0, +∞[", "effect_when_increased": "Augmente le log-odds proportionnellement à β₁."},
                ],
                "visual": {"type": "logit", "interactive_param": {"name": "b1", "label": "Pente β₁", "min": 0.2, "max": 3.0, "step": 0.1, "default": 1.0}, "annotations": ["Linéarité dans l'espace logit"]},
                "svg_diagram": _make_formula_svg("Espace Logit Linéaire", "Un accroissement de X multiplie les odds par exp(β₁)", "#34D399", "vector"),
            },
        ]

    # 5) Fallback universel neutre adapté au titre/sujet exact (sans biais ML)
    label = (topic or (contexts[0].document_title if contexts else "Modèle Scientifique"))[:52]
    return [
        {
            "id": "fm_1",
            "title": f"Loi fondamentale · {label}",
            "formula_latex": r"y(x) = k \cdot f(x; \theta)",
            "intuitive_summary": f"Relation quantitative centrale décrivant l'évolution du système étudié dans « {label} ».",
            "source_page": src,
            "parameters": [
                {"symbol_latex": "k", "name": "Facteur d'échelle", "color": "#818CF8", "role": "Amplitude globale de la réponse du système", "range_or_unit": "ℝ", "effect_when_increased": "Amplifie proportionnellement l'effet observé."},
                {"symbol_latex": r"\theta", "name": "Paramètre intrinsèque", "color": "#34D399", "role": "Caractéristique structurelle propre au phénomène", "range_or_unit": "selon domaine", "effect_when_increased": "Modifie la vitesse ou le régime de transition."},
            ],
            "visual": {"type": "generic_diagram", "interactive_param": {"name": "k", "label": "Facteur k", "min": 0.4, "max": 3.0, "step": 0.1, "default": 1.2}, "annotations": [label]},
            "svg_diagram": _make_formula_svg(label, "Modélisation paramétrique interactive", "#818CF8", "wave"),
        },
        {
            "id": "fm_2",
            "title": f"Taux de variation instantané · {label[:32]}",
            "formula_latex": r"\frac{dy}{dx} = \lim_{\Delta x \to 0} \frac{y(x + \Delta x) - y(x)}{\Delta x}",
            "intuitive_summary": "Mesure la sensibilité locale du phénomène face à une petite variation du paramètre d'entrée.",
            "source_page": src,
            "parameters": [
                {"symbol_latex": r"\Delta x", "name": "Incrément d'entrée", "color": "#38BDF8", "role": "Perturbation infinitésimale de la variable", "range_or_unit": "selon variable", "effect_when_increased": "Lisse la pente locale vers une variation moyenne."},
            ],
            "visual": {"type": "gradient", "interactive_param": {"name": "dx", "label": "Sensibilité", "min": 0.2, "max": 3.0, "step": 0.1, "default": 1.0}, "annotations": ["Pente de la tangente locale"]},
            "svg_diagram": _make_formula_svg("Sensibilité & Taux de Variation", "Mesure locale de l'impact d'une perturbation", "#38BDF8", "vector"),
        },
        {
            "id": "fm_3",
            "title": f"Bilan intégral / Conservation · {label[:30]}",
            "formula_latex": r"\Phi = \int_{a}^{b} \rho(x)\, dx",
            "intuitive_summary": "Cumule la contribution totale du phénomène sur l'ensemble du domaine [a, b].",
            "source_page": src,
            "parameters": [
                {"symbol_latex": r"\rho(x)", "name": "Densité locale", "color": "#F472B6", "role": "Contribution élémentaire en chaque point x", "range_or_unit": "unité / x", "effect_when_increased": "Augmente proportionnellement le bilan global Φ."},
            ],
            "visual": {"type": "normal", "interactive_param": {"name": "width", "label": "Étendue [a, b]", "min": 0.5, "max": 3.0, "step": 0.1, "default": 1.4}, "annotations": ["Aire sous la courbe"]},
            "svg_diagram": _make_formula_svg("Bilan Global & Accumulation", "Intégration des contributions sur le domaine d'étude", "#F472B6", "wave"),
        },
    ]


def _sanitize_stage_code(raw_code: str) -> str:
    """Nettoie le script Three.js / Canvas 2D généré pour exécution isolée dans l'iframe sandboxée."""
    code = str(raw_code or "").strip()
    if code.startswith("```"):
        code = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", code)
        code = re.sub(r"\s*```$", "", code).strip()
    # Bloque tout pattern dangereux avant même l'isolation sandbox
    forbidden = re.compile(
        r"\b(fetch|XMLHttpRequest|WebSocket|localStorage|sessionStorage|document\.cookie|window\.parent\.document|window\.top\.document|eval\s*\()\b",
        re.IGNORECASE,
    )
    if forbidden.search(code):
        raise ValueError("Code de scène rejeté par la politique de sécurité sandbox.")
    if "createScene" not in code:
        raise ValueError("La fonction createScene est absente du script généré.")
    return code


def _parse_stage_json(raw_text: str, topic: str) -> dict[str, Any]:
    data = _extract_json_object(raw_text)
    scene_code = _sanitize_stage_code(data.get("scene_code") or "")
    render_mode = "2d" if str(data.get("render_mode") or "3d").lower() == "2d" else "3d"

    controls: list[dict[str, Any]] = []
    for idx, c in enumerate((data.get("controls") or [])[:4]):
        if not isinstance(c, dict):
            continue
        cname = re.sub(r"[^a-zA-Z0-9_]", "", str(c.get("name") or f"p{idx}")) or f"p{idx}"
        try:
            cmin = float(c.get("min", 0.0))
            cmax = float(c.get("max", 5.0))
            if cmax <= cmin:
                cmin, cmax = 0.0, 5.0
            cstep = max(0.01, float(c.get("step", 0.1)))
            cdef = max(cmin, min(cmax, float(c.get("default", (cmin + cmax) / 2))))
        except Exception:
            cmin, cmax, cstep, cdef = 0.0, 5.0, 0.1, 1.0
        controls.append(
            {
                "name": cname,
                "label": str(c.get("label") or cname).strip()[:36],
                "min": cmin,
                "max": cmax,
                "step": cstep,
                "default": cdef,
                "unit": str(c.get("unit") or "").strip()[:12],
            }
        )
    if not controls:
        controls = [{"name": "intensity", "label": "Intensité", "min": 0.3, "max": 3.0, "step": 0.1, "default": 1.2, "unit": ""}]

    formulas: list[dict[str, Any]] = []
    for f in (data.get("formulas") or [])[:4]:
        if not isinstance(f, dict):
            continue
        flatex = _strip_math_delims(f.get("formula_latex") or "")
        ftitle = str(f.get("title") or "").strip()
        if not flatex or not ftitle:
            continue
        fparams: list[dict[str, Any]] = []
        for pi, p in enumerate((f.get("parameters") or [])[:6]):
            if not isinstance(p, dict):
                continue
            sym = _strip_math_delims(p.get("symbol_latex") or "")
            if not sym:
                continue
            col = str(p.get("color") or _FORMULA_COLORS[pi % len(_FORMULA_COLORS)]).strip()
            if not re.match(r"^#[0-9a-fA-F]{6}$", col):
                col = _FORMULA_COLORS[pi % len(_FORMULA_COLORS)]
            fparams.append(
                {
                    "symbol_latex": sym,
                    "name": str(p.get("name") or sym).strip(),
                    "color": col,
                    "role": str(p.get("role") or "").strip(),
                    "effect_when_increased": str(p.get("effect_when_increased") or "").strip(),
                }
            )
        formulas.append(
            {
                "title": ftitle[:70],
                "formula_latex": flatex,
                "intuitive_summary": str(f.get("intuitive_summary") or "").strip()[:220],
                "parameters": fparams,
            }
        )

    return {
        "topic": topic,
        "title": _strip_markdown_noise(data.get("title") or topic)[:84],
        "subject_domain": str(data.get("subject_domain") or "Sciences").strip()[:40],
        "render_mode": render_mode,
        "description": str(data.get("description") or f"Simulation interactive 3D générée pour « {topic} ».").strip()[:300],
        "formulas": formulas,
        "controls": controls,
        "scene_code": scene_code,
    }


def build_fallback_stage(
    topic: str, contexts: list[RetrievedChunk], mode: str = "auto"
) -> dict[str, Any]:
    """Génère une scène 3D Three.js riche et sur mesure par domaine (fallback hors-ligne / tests)."""
    low = (topic or "").lower()

    # 1) Relativité générale / Trou noir / Gravité / Espace-temps
    if re.search(r"relativit|einstein|schwarzschild|trou\s*noir|black\s*hole|gravit|espace[- ]temps|spacetime|orbit", low):
        scene_code = """function createScene(container, THREE, OrbitControls, params) {
  let state = Object.assign({ mass: 1.8, impact: 2.3, spin: 0.6 }, params);
  let playing = true, raf = null, t = 0;
  const W = Math.max(300, container.clientWidth), H = Math.max(260, container.clientHeight);
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(W, H);
  renderer.setClearColor(0x06070b, 1);
  container.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(45, W / H, 0.1, 150);
  camera.position.set(0, 6.2, 8.8);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;

  scene.add(new THREE.AmbientLight(0xdbeafe, 0.65));
  const pl = new THREE.PointLight(0x818cf8, 2.2, 35); pl.position.set(5, 8, 5); scene.add(pl);
  const pl2 = new THREE.PointLight(0x38bdf8, 1.5, 30); pl2.position.set(-6, 4, -5); scene.add(pl2);

  // Curved 3D Spacetime Well (Flamm's Paraboloid inspired)
  const geo = new THREE.PlaneGeometry(11, 11, 56, 56);
  geo.rotateX(-Math.PI / 2);
  const mat = new THREE.MeshPhongMaterial({ color: 0x6366f1, wireframe: true, transparent: true, opacity: 0.58, shininess: 80 });
  const mesh = new THREE.Mesh(geo, mat);
  scene.add(mesh);

  // Event Horizon + Accretion Halo
  const bh = new THREE.Mesh(new THREE.SphereGeometry(0.65, 32, 32), new THREE.MeshBasicMaterial({ color: 0x040508 }));
  scene.add(bh);
  const ring = new THREE.Mesh(
    new THREE.TorusGeometry(1.15, 0.055, 16, 72),
    new THREE.MeshBasicMaterial({ color: 0xfbbf24 })
  );
  ring.rotation.x = Math.PI / 2;
  scene.add(ring);

  // Orbiting Photon Geodesic + Trail
  const photon = new THREE.Mesh(
    new THREE.SphereGeometry(0.14, 16, 16),
    new THREE.MeshBasicMaterial({ color: 0x34d399 })
  );
  scene.add(photon);
  const trailPts = [];
  const trailGeo = new THREE.BufferGeometry();
  const trailLine = new THREE.Line(trailGeo, new THREE.LineBasicMaterial({ color: 0x34d399 }));
  scene.add(trailLine);

  function deformMesh() {
    const pos = geo.attributes.position;
    const M = Number(state.mass) || 1.8;
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i), z = pos.getZ(i);
      const r = Math.sqrt(x * x + z * z + 0.55);
      const y = - (M * 1.45) / r;
      pos.setY(i, y);
    }
    pos.needsUpdate = true;
    geo.computeVertexNormals();
    const rs = 0.35 + M * 0.16;
    bh.scale.setScalar(rs / 0.65);
    bh.position.y = -(M * 1.45) / Math.sqrt(0.55) + rs * 0.7;
    ring.scale.setScalar(0.75 + M * 0.28);
    ring.position.y = bh.position.y + 0.08;
  }
  deformMesh();

  function animate() {
    raf = requestAnimationFrame(animate);
    if (playing) {
      t += 0.018 * (0.6 + (Number(state.spin) || 0.6));
      const M = Number(state.mass) || 1.8;
      const rad = Math.max(1.2, Number(state.impact) || 2.3);
      const px = Math.cos(t) * rad;
      const pz = Math.sin(t) * rad * (1 - 0.12 * Math.sin(t * 0.5));
      const py = -(M * 1.45) / Math.sqrt(px * px + pz * pz + 0.55) + 0.16;
      photon.position.set(px, py, pz);
      ring.rotation.z = t * 0.6;
      trailPts.push(new THREE.Vector3(px, py, pz));
      if (trailPts.length > 90) trailPts.shift();
      trailGeo.setFromPoints(trailPts);
    }
    controls.update();
    renderer.render(scene, camera);
  }
  animate();

  return {
    update(next) { state = Object.assign(state, next); deformMesh(); },
    setPlaying(p) { playing = Boolean(p); },
    resetCamera() { camera.position.set(0, 6.2, 8.8); controls.target.set(0, -0.5, 0); controls.update(); },
    dispose() { if (raf) cancelAnimationFrame(raf); renderer.dispose(); }
  };
}"""
        return {
            "topic": topic,
            "title": "Courbure de l'Espace-Temps · Relativité Générale",
            "subject_domain": "Astrophysique & Relativité",
            "render_mode": "3d",
            "description": "La masse M creuse la métrique 3D de l'espace-temps et agrandit l'horizon de Schwarzschild r_s, déviant la géodésique du photon émeraude.",
            "controls": [
                {"name": "mass", "label": "Masse M (courbure)", "min": 0.4, "max": 4.2, "step": 0.1, "default": 1.8, "unit": "M☉"},
                {"name": "impact", "label": "Rayon orbital b", "min": 1.4, "max": 4.6, "step": 0.1, "default": 2.4, "unit": "r_s"},
                {"name": "spin", "label": "Vitesse géodésique", "min": 0.1, "max": 2.2, "step": 0.1, "default": 0.8, "unit": "c"},
            ],
            "formulas": [
                {
                    "title": "Équations de champ d'Einstein",
                    "formula_latex": r"G_{\mu\nu} + \Lambda g_{\mu\nu} = \frac{8\pi G}{c^4} T_{\mu\nu}",
                    "intuitive_summary": "La matière-énergie courbe l'espace-temps ; cette courbure dicte le mouvement de la matière et de la lumière.",
                    "parameters": [
                        {"symbol_latex": r"G_{\mu\nu}", "name": "Tenseur de courbure", "color": "#818CF8", "role": "Géométrie de l'espace-temps", "effect_when_increased": "Puits gravitationnel plus profond"},
                        {"symbol_latex": r"T_{\mu\nu}", "name": "Énergie-impulsion", "color": "#34D399", "role": "Source de gravité", "effect_when_increased": "Augmente la déviation des photons"},
                    ],
                },
                {
                    "title": "Rayon de Schwarzschild",
                    "formula_latex": r"r_s = \frac{2 G M}{c^2}",
                    "intuitive_summary": "Rayon de l'horizon des événements au-delà duquel rien, pas même la lumière, ne s'échappe.",
                    "parameters": [
                        {"symbol_latex": "M", "name": "Masse de l'astre", "color": "#FBBF24", "role": "Détermine la taille du trou noir", "effect_when_increased": "Agrandit proportionnellement l'anneau d'horizon"},
                    ],
                },
            ],
            "scene_code": scene_code,
        }

    # 2) Théorie des cordes / Harmoniques / Calabi-Yau / Quantique
    if re.search(r"corde|string\s*theory|calabi|quantiqu|harmoniqu|boson|fermion|vibration", low):
        scene_code = """function createScene(container, THREE, OrbitControls, params) {
  let state = Object.assign({ mode: 3, tension: 1.4, amplitude: 0.75 }, params);
  let playing = true, raf = null, t = 0;
  const W = Math.max(300, container.clientWidth), H = Math.max(260, container.clientHeight);
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(W, H);
  renderer.setClearColor(0x06070b, 1);
  container.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(45, W / H, 0.1, 150);
  camera.position.set(0, 3.2, 7.6);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;

  scene.add(new THREE.AmbientLight(0xe0e7ff, 0.6));
  const l1 = new THREE.PointLight(0x818cf8, 2.2, 30); l1.position.set(5, 6, 5); scene.add(l1);
  const l2 = new THREE.PointLight(0x38bdf8, 1.8, 30); l2.position.set(-5, -3, 4); scene.add(l2);

  // Calabi-Yau Inspired Compact Manifold (Glowing Torus Knot)
  const knot = new THREE.Mesh(
    new THREE.TorusKnotGeometry(1.15, 0.22, 128, 20, 3, 5),
    new THREE.MeshPhongMaterial({ color: 0x6366f1, emissive: 0x312e81, wireframe: true, transparent: true, opacity: 0.35 })
  );
  scene.add(knot);

  // 3D Vibrating Closed & Open Harmonic Strings
  const N = 96;
  const closedGeo = new THREE.BufferGeometry();
  const closedLine = new THREE.LineLoop(closedGeo, new THREE.LineBasicMaterial({ color: 0x38bdf8 }));
  scene.add(closedLine);

  const openGeo = new THREE.BufferGeometry();
  const openLine = new THREE.Line(openGeo, new THREE.LineBasicMaterial({ color: 0x34d399 }));
  scene.add(openLine);

  function updateStrings() {
    const n = Math.max(1, Math.round(Number(state.mode) || 3));
    const amp = Number(state.amplitude) || 0.75;
    const cPts = [], oPts = [];
    for (let i = 0; i < N; i++) {
      const a = (i / N) * Math.PI * 2;
      const r = 2.6 + amp * 0.45 * Math.sin(n * a) * Math.cos(t * 2.2);
      const y = amp * 0.55 * Math.cos(n * a + t * 1.6);
      cPts.push(new THREE.Vector3(Math.cos(a) * r, y, Math.sin(a) * r));
      const u = (i / (N - 1)) * 6.4 - 3.2;
      const sy = amp * 0.9 * Math.sin((n * Math.PI * (i / (N - 1)))) * Math.cos(t * 2.6);
      const sz = amp * 0.4 * Math.sin((n * Math.PI * (i / (N - 1)))) * Math.sin(t * 2.6);
      oPts.push(new THREE.Vector3(u, sy - 1.65, sz));
    }
    closedGeo.setFromPoints(cPts);
    openGeo.setFromPoints(oPts);
  }
  updateStrings();

  function animate() {
    raf = requestAnimationFrame(animate);
    if (playing) {
      t += 0.025 * (Number(state.tension) || 1.4);
      knot.rotation.y += 0.006;
      knot.rotation.x += 0.003;
      updateStrings();
    }
    controls.update();
    renderer.render(scene, camera);
  }
  animate();

  return {
    update(next) { state = Object.assign(state, next); updateStrings(); },
    setPlaying(p) { playing = Boolean(p); },
    resetCamera() { camera.position.set(0, 3.2, 7.6); controls.target.set(0, 0, 0); controls.update(); },
    dispose() { if (raf) cancelAnimationFrame(raf); renderer.dispose(); }
  };
}"""
        return {
            "topic": topic,
            "title": "Cordes Vibratoires & Variété de Calabi-Yau 3D",
            "subject_domain": "Physique Théorique",
            "render_mode": "3d",
            "description": "Observez une corde fermée (cyan) et une corde ouverte (émeraude) vibrer autour d'une variété compactifiée : chaque mode harmonique n correspond à une particule distincte.",
            "controls": [
                {"name": "mode", "label": "Mode harmonique n", "min": 1, "max": 8, "step": 1, "default": 3, "unit": ""},
                {"name": "tension", "label": "Tension T", "min": 0.4, "max": 3.0, "step": 0.1, "default": 1.4, "unit": "T₀"},
                {"name": "amplitude", "label": "Amplitude quantique", "min": 0.2, "max": 1.5, "step": 0.05, "default": 0.75, "unit": "ℓ_s"},
            ],
            "formulas": [
                {
                    "title": "Action de Nambu-Goto",
                    "formula_latex": r"S = -T \iint d\tau\, d\sigma \sqrt{-\det(\gamma_{ab})}",
                    "intuitive_summary": "La corde évolue en minimisant l'aire de sa feuille d'univers dans l'espace-temps à 10 dimensions.",
                    "parameters": [
                        {"symbol_latex": "T", "name": "Tension", "color": "#818CF8", "role": "Énergie par unité de longueur", "effect_when_increased": "Accélère la fréquence propre de vibration"},
                    ],
                },
                {
                    "title": "Quantification de la masse",
                    "formula_latex": r"M^2 = \frac{1}{\alpha'}(N - a)",
                    "intuitive_summary": "Chaque harmonique N génère une masse et un spin différents (photon, graviton, quark).",
                    "parameters": [
                        {"symbol_latex": "N", "name": "Harmonique", "color": "#34D399", "role": "Nombre de nœuds vibratoires", "effect_when_increased": "Augmente le nombre d'ondes sur la corde et la masse"},
                    ],
                },
            ],
            "scene_code": scene_code,
        }

    # 3) Biologie / ADN / Molécule
    if re.search(r"\badn\b|\bdna\b|h[eé]lice|g[eé]n[eé]tiq|mol[eé]cul|biolog|prot[eé]in", low):
        scene_code = """function createScene(container, THREE, OrbitControls, params) {
  let state = Object.assign({ twist: 0.48, speed: 0.8, pairs: 22 }, params);
  let playing = true, raf = null;
  const W = Math.max(300, container.clientWidth), H = Math.max(260, container.clientHeight);
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(W, H);
  renderer.setClearColor(0x06070b, 1);
  container.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(45, W / H, 0.1, 150);
  camera.position.set(0, 1.5, 9.5);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  scene.add(new THREE.AmbientLight(0xffffff, 0.7));
  const pl = new THREE.PointLight(0x38bdf8, 2, 30); pl.position.set(6, 6, 6); scene.add(pl);

  const helix = new THREE.Group();
  scene.add(helix);

  function rebuild() {
    while (helix.children.length) helix.remove(helix.children[0]);
    const n = Math.round(Number(state.pairs) || 22);
    const tw = Number(state.twist) || 0.48;
    const spGeo = new THREE.SphereGeometry(0.18, 16, 16);
    const m1 = new THREE.MeshStandardMaterial({ color: 0x38bdf8, emissive: 0x0284c7, emissiveIntensity: 0.6 });
    const m2 = new THREE.MeshStandardMaterial({ color: 0xf472b6, emissive: 0xdb2777, emissiveIntensity: 0.6 });
    const barMat = new THREE.MeshStandardMaterial({ color: 0x34d399, emissive: 0x059669, emissiveIntensity: 0.4 });
    for (let i = 0; i < n; i++) {
      const y = (i - n / 2) * 0.34;
      const a = i * tw;
      const x1 = Math.cos(a) * 1.4, z1 = Math.sin(a) * 1.4;
      const x2 = -x1, z2 = -z1;
      const s1 = new THREE.Mesh(spGeo, m1); s1.position.set(x1, y, z1); helix.add(s1);
      const s2 = new THREE.Mesh(spGeo, m2); s2.position.set(x2, y, z2); helix.add(s2);
      const rung = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.05, 2.8, 8), barMat);
      rung.position.set(0, y, 0);
      rung.rotation.z = Math.PI / 2;
      rung.rotation.y = -a;
      helix.add(rung);
    }
  }
  rebuild();

  function animate() {
    raf = requestAnimationFrame(animate);
    if (playing) helix.rotation.y += 0.012 * (Number(state.speed) || 0.8);
    controls.update();
    renderer.render(scene, camera);
  }
  animate();

  return {
    update(next) { state = Object.assign(state, next); rebuild(); },
    setPlaying(p) { playing = Boolean(p); },
    resetCamera() { camera.position.set(0, 1.5, 9.5); controls.target.set(0, 0, 0); controls.update(); },
    dispose() { if (raf) cancelAnimationFrame(raf); renderer.dispose(); }
  };
}"""
        return {
            "topic": topic,
            "title": "Double Hélice d'ADN Interactive 3D",
            "subject_domain": "Biologie Moléculaire",
            "render_mode": "3d",
            "description": "Explorez les deux brins complémentaires (cyan & rose) reliés par des paires de bases hydrogénées (A-T / C-G) en rotation 3D.",
            "controls": [
                {"name": "twist", "label": "Pas hélicoïdal", "min": 0.2, "max": 0.9, "step": 0.04, "default": 0.48, "unit": "rad"},
                {"name": "pairs", "label": "Paires de bases", "min": 10, "max": 32, "step": 2, "default": 22, "unit": "pb"},
                {"name": "speed", "label": "Rotation", "min": 0.1, "max": 2.5, "step": 0.1, "default": 0.8, "unit": "×"},
            ],
            "formulas": [
                {
                    "title": "Règle de Chargaff",
                    "formula_latex": r"[A] = [T] \quad \text{et} \quad [C] = [G]",
                    "intuitive_summary": "Complémentarité stricte des bases azotées assurant la réplication fidèle du génome.",
                    "parameters": [
                        {"symbol_latex": "[A],[T]", "name": "Adénine / Thymine", "color": "#38BDF8", "role": "2 liaisons hydrogène", "effect_when_increased": "Modifie la température de fusion de la double hélice"},
                    ],
                }
            ],
            "scene_code": scene_code,
        }

    # 4) Universel : surface paramétrique 3D adaptative au sujet exact
    scene_code = """function createScene(container, THREE, OrbitControls, params) {
  let state = Object.assign({ scale: 1.3, freq: 1.2, phase: 0.8 }, params);
  let playing = true, raf = null, t = 0;
  const W = Math.max(300, container.clientWidth), H = Math.max(260, container.clientHeight);
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(W, H);
  renderer.setClearColor(0x06070b, 1);
  container.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(45, W / H, 0.1, 150);
  camera.position.set(5.6, 4.8, 6.2);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  scene.add(new THREE.AmbientLight(0xdbeafe, 0.7));
  const dl = new THREE.DirectionalLight(0x818cf8, 1.6); dl.position.set(5, 8, 5); scene.add(dl);
  const grid = new THREE.GridHelper(8, 16, 0x4f46e5, 0x1e2235); grid.position.y = -1.6; scene.add(grid);

  const geo = new THREE.PlaneGeometry(6.8, 6.8, 48, 48);
  geo.rotateX(-Math.PI / 2);
  const pos = geo.attributes.position;
  const colors = new Float32Array(pos.count * 3);
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  const mesh = new THREE.Mesh(geo, new THREE.MeshPhongMaterial({ vertexColors: true, side: THREE.DoubleSide, shininess: 85 }));
  scene.add(mesh);
  const wire = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ color: 0xa5b4fc, wireframe: true, transparent: true, opacity: 0.16 }));
  scene.add(wire);

  function updateSurf() {
    const s = Number(state.scale) || 1.3;
    const f = Number(state.freq) || 1.2;
    const cAttr = geo.attributes.color;
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i), z = pos.getZ(i);
      const r = Math.sqrt(x * x + z * z);
      const y = s * Math.cos(r * f - t) * Math.exp(-r * 0.22);
      pos.setY(i, y);
      const u = Math.max(0, Math.min(1, (y + 1.8) / 3.6));
      cAttr.setXYZ(i, 0.25 + u * 0.55, 0.52 + (1 - Math.abs(u - 0.5)) * 0.35, 0.96 - u * 0.2);
    }
    pos.needsUpdate = true;
    cAttr.needsUpdate = true;
    geo.computeVertexNormals();
  }
  updateSurf();

  function animate() {
    raf = requestAnimationFrame(animate);
    if (playing) {
      t += 0.025 * (Number(state.phase) || 0.8);
      updateSurf();
    }
    controls.update();
    renderer.render(scene, camera);
  }
  animate();

  return {
    update(next) { state = Object.assign(state, next); updateSurf(); },
    setPlaying(p) { playing = Boolean(p); },
    resetCamera() { camera.position.set(5.6, 4.8, 6.2); controls.target.set(0, 0, 0); controls.update(); },
    dispose() { if (raf) cancelAnimationFrame(raf); renderer.dispose(); }
  };
}"""
    return {
        "topic": topic,
        "title": f"Stage 3D Interactif · {topic[:54]}",
        "subject_domain": "Modélisation Scientifique",
        "render_mode": "3d",
        "description": f"Surface dynamique 3D générée pour explorer les relations et variations de « {topic} » en temps réel.",
        "controls": [
            {"name": "scale", "label": "Amplitude A", "min": 0.3, "max": 2.5, "step": 0.1, "default": 1.3, "unit": ""},
            {"name": "freq", "label": "Fréquence ω", "min": 0.4, "max": 3.0, "step": 0.1, "default": 1.2, "unit": "rad"},
            {"name": "phase", "label": "Vitesse d'évolution", "min": 0.1, "max": 2.4, "step": 0.1, "default": 0.8, "unit": "×"},
        ],
        "formulas": [
            {
                "title": f"Champ harmonique · {topic[:36]}",
                "formula_latex": r"\Psi(r, t) = A \cos(\omega r - v t)\, e^{-\gamma r}",
                "intuitive_summary": "Visualise la propagation et l'atténuation spatiale d'un champ continu en trois dimensions.",
                "parameters": [
                    {"symbol_latex": "A", "name": "Amplitude", "color": "#818CF8", "role": "Hauteur maximale du champ", "effect_when_increased": "Accentue les crêtes et creux 3D"},
                    {"symbol_latex": r"\omega", "name": "Fréquence spatiale", "color": "#38BDF8", "role": "Densité des oscillations radiales", "effect_when_increased": "Multiplie les anneaux concentriques"},
                ],
            }
        ],
        "scene_code": scene_code,
    }


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    match = re.search(r"\{[\s\S]*\}", cleaned)
    if match:
        cleaned = match.group(0)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        repaired = re.sub(
            r'\\(["\\/bfnrt]|u[0-9a-fA-F]{4})|\\',
            lambda m: m.group(0) if m.group(1) else r"\\",
            cleaned,
        )
        data = json.loads(repaired)
    if not isinstance(data, dict):
        raise ValueError("La sortie JSON n'est pas un objet.")
    return data


def _strip_markdown_noise(text: str) -> str:
    """Nettoie totalement le Markdown brut, pipes de tableaux et commandes LaTeX pour un SVG propre."""
    s = str(text or "")
    s = re.sub(r"```[\s\S]*?```", " ", s)
    s = re.sub(r"\|[-:\s|]+\|", " ", s)
    s = s.replace("|", " · ")
    s = re.sub(r"[#*_`~]+", "", s)
    s = re.sub(r"\$\$?", "", s)
    s = re.sub(r"\\(?:frac|text|mathbf|mathrm|left|right|cdot|times)\b", " ", s)
    s = re.sub(r"[{}]", "", s)
    s = re.sub(r"\s*·\s*(?:·\s*)+", " · ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _parse_mindmap_json(raw_text: str) -> dict[str, Any]:
    data = _extract_json_object(raw_text)
    raw_nodes = data.get("nodes") or []
    raw_edges = data.get("edges") or []
    if not isinstance(raw_nodes, list) or len(raw_nodes) < 2:
        raise ValueError("Graphe de connaissances insuffisant.")

    nodes: list[dict[str, Any]] = []
    valid_ids: set[str] = set()
    for idx, n in enumerate(raw_nodes[:14]):
        if not isinstance(n, dict):
            continue
        nid = str(n.get("id") or f"n{idx}").strip()
        label = _strip_markdown_noise(n.get("label") or "")[:44]
        if not nid or not label or nid in valid_ids:
            continue
        summary = str(n.get("summary") or f"Notion clé du cours : {label}.").strip()
        formula = _strip_math_delims(n.get("formula_latex") or "") or None
        if formula and formula.lower() in ("null", "none", "n/a", "-"):
            formula = None
        src_page = str(n.get("source_page") or "").strip() or None
        try:
            lvl = max(0, min(3, int(n.get("level", 0 if idx == 0 else (1 if idx <= 4 else 2)))))
        except Exception:
            lvl = 0 if idx == 0 else 1
        color = str(n.get("color") or _FORMULA_COLORS[idx % len(_FORMULA_COLORS)]).strip()
        if not re.match(r"^#[0-9a-fA-F]{6}$", color):
            color = _FORMULA_COLORS[idx % len(_FORMULA_COLORS)]
        valid_ids.add(nid)
        nodes.append(
            {
                "id": nid,
                "label": label,
                "category": str(n.get("category") or ("Thème Central" if lvl == 0 else "Concept")).strip()[:26],
                "summary": summary,
                "formula_latex": formula,
                "source_page": src_page,
                "level": lvl,
                "color": color,
            }
        )

    if len(nodes) < 2:
        raise ValueError("Pas assez de nœuds valides pour le graphe.")

    root_id = next((n["id"] for n in nodes if n["level"] == 0), nodes[0]["id"])
    edges: list[dict[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    if isinstance(raw_edges, list):
        for e in raw_edges[:28]:
            if not isinstance(e, dict):
                continue
            src = str(e.get("source") or "").strip()
            tgt = str(e.get("target") or "").strip()
            if src in valid_ids and tgt in valid_ids and src != tgt and (src, tgt) not in seen_pairs:
                seen_pairs.add((src, tgt))
                edges.append(
                    {
                        "source": src,
                        "target": tgt,
                        "relation": str(e.get("relation") or "relie").strip()[:22],
                    }
                )

    connected = {root_id}
    for e in edges:
        connected.add(e["source"])
        connected.add(e["target"])
    for n in nodes:
        if n["id"] not in connected:
            edges.append({"source": root_id, "target": n["id"], "relation": "inclut"})

    return {
        "title": _strip_markdown_noise(data.get("title") or nodes[0]["label"])[:70],
        "nodes": nodes,
        "edges": edges,
    }


def build_fallback_mindmap(contexts: list[RetrievedChunk]) -> dict[str, Any]:
    """Construit un graphe de connaissances structuré hors-ligne depuis les passages indexés."""
    root_title = contexts[0].document_title if contexts else "Architecture & IA"
    root_src = f"{contexts[0].document_title}, p. {contexts[0].page_number}" if contexts else "Cours"
    nodes: list[dict[str, Any]] = [
        {
            "id": "n0",
            "label": root_title[:36],
            "category": "Thème Central",
            "summary": f"Vue d'ensemble structurée des concepts, mécanismes et méthodes clés issus de « {root_title} ».",
            "formula_latex": None,
            "source_page": root_src,
            "level": 0,
            "color": "#818CF8",
        }
    ]
    edges: list[dict[str, str]] = []
    all_text = " ".join(c.text for c in contexts)
    tokens = [
        t for t in normalize_for_lexical(all_text).split()
        if len(t) >= 5 and t not in FRENCH_STOPWORDS and not t.isdigit()
    ]
    top_terms = [w for w, _ in Counter(tokens).most_common(9)]
    if len(top_terms) < 5:
        top_terms = ["architecture", "embeddings", "vectorisation", "validation", "evaluation", "optimisation"]

    for idx, term in enumerate(top_terms[:8], start=1):
        match_chunk = next((c for c in contexts if term in normalize_for_lexical(c.text)), contexts[idx % len(contexts)] if contexts else None)
        excerpt = _strip_markdown_noise(match_chunk.text[:220]) if match_chunk else f"Concept fondamental : {term}."
        src_p = f"{match_chunk.document_title}, p. {match_chunk.page_number}" if match_chunk else root_src
        lvl = 1 if idx <= 3 else 2
        nid = f"n{idx}"
        nodes.append(
            {
                "id": nid,
                "label": term.capitalize(),
                "category": "Pilier" if lvl == 1 else "Concept",
                "summary": excerpt,
                "formula_latex": None,
                "source_page": src_p,
                "level": lvl,
                "color": _FORMULA_COLORS[idx % len(_FORMULA_COLORS)],
            }
        )
        parent_id = "n0" if lvl == 1 else f"n{((idx - 4) % 3) + 1}"
        edges.append({"source": parent_id, "target": nid, "relation": "structure" if lvl == 1 else "approfondit"})

    if len(nodes) >= 5:
        edges.append({"source": "n1", "target": "n2", "relation": "prérequis"})
        edges.append({"source": "n2", "target": "n3", "relation": "valide"})

    return {"title": f"Graphe · {root_title[:52]}", "nodes": nodes, "edges": edges}


def _parse_audio_script_json(raw_text: str, language: str = "fr") -> dict[str, Any]:
    data = _extract_json_object(raw_text)
    raw_turns = data.get("turns") or []
    if not isinstance(raw_turns, list) or len(raw_turns) < 2:
        raise ValueError("Script audio vide ou invalide.")

    turns: list[dict[str, str]] = []
    for idx, t in enumerate(raw_turns[:16]):
        if not isinstance(t, dict):
            continue
        spk_raw = str(t.get("speaker") or "").strip().lower()
        speaker = "Host A" if ("a" in spk_raw or idx % 2 == 0 and "b" not in spk_raw) else "Host B"
        name = str(t.get("name") or ("Alex" if speaker == "Host A" else "Maya")).strip()[:20]
        spoken = _strip_markdown_noise(t.get("text") or "")
        if not spoken:
            continue
        turns.append({"speaker": speaker, "name": name, "text": spoken})

    if len(turns) < 2:
        raise ValueError("Trop peu de répliques audio valides.")

    word_count = sum(len(t["text"].split()) for t in turns)
    est_seconds = max(30, int(round(word_count / 2.45)))
    default_title = "Briefing Audio IA" if language == "fr" else "AI Audio Study Briefing"
    return {
        "title": _strip_markdown_noise(data.get("title") or default_title)[:90],
        "subtitle": _strip_markdown_noise(data.get("subtitle") or "Discussion pédagogique à deux voix ancrée dans vos PDF.")[:140],
        "turns": turns,
        "estimated_seconds": est_seconds,
    }


def build_fallback_audio_script(
    contexts: list[RetrievedChunk], language: str = "fr"
) -> dict[str, Any]:
    """Génère un podcast 2 voix fluide et sourcé en mode hors-ligne."""
    doc_title = contexts[0].document_title if contexts else "votre cours"
    snippets = [
        _strip_markdown_noise(c.text)[:210]
        for c in contexts[:4]
        if len(c.text.strip()) >= 35
    ] or ["Ce support présente les fondamentaux méthodologiques et techniques du module."]

    if language == "en":
        turns = [
            {"speaker": "Host A", "name": "Alex", "text": f"Welcome back to EduRAG Audio Studio! Today we are unpacking {doc_title} in just a few clear minutes."},
            {"speaker": "Host B", "name": "Maya", "text": f"Thanks Alex! The big picture is actually super intuitive. Here is the first pillar directly from your slides: {snippets[0]}"},
            {"speaker": "Host A", "name": "Alex", "text": "That sets the stage really well. What is the key mechanism students usually miss on exams?"},
            {"speaker": "Host B", "name": "Maya", "text": f"Great question. Pay close attention to this detail: {snippets[min(1, len(snippets)-1)]}"},
            {"speaker": "Host A", "name": "Alex", "text": "And how does that connect to practical evaluation and reliability?"},
            {"speaker": "Host B", "name": "Maya", "text": f"Exactly where it matters most: {snippets[min(2, len(snippets)-1)]} Keep that mental model sharp and you will ace the exam!"},
        ]
        title = f"Audio Overview · {doc_title[:56]}"
        subtitle = "Two-host study briefing grounded in your selected PDF slides."
    else:
        turns = [
            {"speaker": "Host A", "name": "Alex", "text": f"Bienvenue dans EduRAG Audio Studio ! Aujourd'hui, on décrypte ensemble le cours {doc_title} de façon claire et vivante."},
            {"speaker": "Host B", "name": "Maya", "text": f"Salut Alex ! L'idée centrale est beaucoup plus intuitive qu'elle n'y paraît. Voici le premier pilier tiré directement du support : {snippets[0]}"},
            {"speaker": "Host A", "name": "Alex", "text": "C'est déjà beaucoup plus limpide ! Quel est le point technique clé qui tombe souvent à l'examen ?"},
            {"speaker": "Host B", "name": "Maya", "text": f"Excellente question. Retenez particulièrement cet enchaînement : {snippets[min(1, len(snippets)-1)]}"},
            {"speaker": "Host A", "name": "Alex", "text": "Et concrètement, comment tout cela s'articule dans la pratique ou la validation ?"},
            {"speaker": "Host B", "name": "Maya", "text": f"C'est là que tout prend sens : {snippets[min(2, len(snippets)-1)]} Gardez cette analogie en tête pour vos révisions, et vous serez parfaitement prêt !"},
        ]
        title = f"Podcast Révision · {doc_title[:56]}"
        subtitle = "Briefing audio à deux voix ancré dans vos supports de cours PDF."

    word_count = sum(len(t["text"].split()) for t in turns)
    return {
        "title": title,
        "subtitle": subtitle,
        "turns": turns,
        "estimated_seconds": max(35, int(round(word_count / 2.45))),
    }


_VALID_STAGE_KINDS: set[str] = {
    "custom_3d",
    "math_curve",
    "3d_surface",
    "physics_sim",
    "history_timeline",
    "literature_stage",
    "concept_flow",
}


def _parse_live_lesson_json(raw_text: str, fallback_lang: str = "fr") -> dict[str, Any]:
    data = _extract_json_object(raw_text)
    raw_scenes = data.get("scenes") or []
    if not isinstance(raw_scenes, list) or not raw_scenes:
        raise ValueError("Aucune scène générée pour la leçon live.")

    lang = "en" if str(data.get("language") or fallback_lang).lower().startswith("en") else "fr"
    scenes: list[dict[str, Any]] = []
    for idx, sc in enumerate(raw_scenes[:6], start=1):
        if not isinstance(sc, dict):
            continue
        title = _strip_markdown_noise(sc.get("title") or f"Étape {idx}")[:90]
        spoken = clean_text_for_speech(sc.get("spoken_text") or "", lang=lang)
        if not spoken:
            continue
        kp_raw = sc.get("key_points") or []
        key_points = [str(k).strip()[:160] for k in kp_raw[:4] if str(k).strip()] if isinstance(kp_raw, list) else []
        formula = _strip_math_delims(sc.get("formula_latex") or "") or None
        if formula and formula.lower() in ("null", "none", "n/a", "-"):
            formula = None

        st_raw = sc.get("stage") if isinstance(sc.get("stage"), dict) else {}
        kind = str(st_raw.get("kind") or "concept_flow").strip().lower()
        if kind == "custom_3d":
            kind = "3d_surface"
        if kind not in _VALID_STAGE_KINDS:
            kind = "concept_flow"
        preset = str(st_raw.get("preset") or "").strip().lower() or None
        if preset in ("null", "none"):
            preset = None
        params = st_raw.get("params") if isinstance(st_raw.get("params"), dict) else {}
        items = [it for it in (st_raw.get("items") or [])[:7] if isinstance(it, dict)] if isinstance(st_raw.get("items"), list) else []
        try:
            active_idx = max(0, int(st_raw.get("active_index", idx - 1)))
        except Exception:
            active_idx = idx - 1

        scenes.append(
            {
                "id": str(sc.get("id") or f"beat_{idx}"),
                "title": title,
                "spoken_text": spoken,
                "key_points": key_points,
                "formula_latex": formula,
                "stage": {
                    "kind": kind,
                    "preset": preset,
                    "title": _strip_markdown_noise(st_raw.get("title") or title)[:80],
                    "subtitle": _strip_markdown_noise(st_raw.get("subtitle") or "")[:120] or None,
                    "params": params,
                    "items": items,
                    "quote": str(st_raw.get("quote") or "").strip()[:260] or None,
                    "author": str(st_raw.get("author") or "").strip()[:80] or None,
                    "work": str(st_raw.get("work") or "").strip()[:100] or None,
                    "active_index": active_idx,
                },
            }
        )

    if not scenes:
        raise ValueError("Aucune scène valide dans la leçon live.")

    return {
        "lesson_title": _strip_markdown_noise(data.get("lesson_title") or scenes[0]["title"])[:100],
        "subject": str(data.get("subject") or "Sciences").strip()[:40],
        "language": lang,
        "scenes": scenes,
    }


def build_fallback_live_lesson(
    prompt: str,
    contexts: list[RetrievedChunk],
    language: str = "fr",
) -> dict[str, Any]:
    """Construit une leçon live multi-scènes riche et thématisée en mode hors-ligne."""
    lang = "en" if language == "en" else "fr"
    low = prompt.lower()

    # 0) Relativité Générale / Théorie des Cordes (Stage 3D adaptatif)
    if re.search(r"relativit|einstein|schwarzschild|trou\s*noir|espace[- ]temps|corde|string\s*theory|calabi", low):
        is_strings = bool(re.search(r"corde|string\s*theory|calabi", low))
        if is_strings:
            return {
                "lesson_title": f"Théorie des Cordes 3D · {prompt[:46]}",
                "subject": "Physique Théorique",
                "language": lang,
                "scenes": [
                    {
                        "id": "beat_1",
                        "title": "La guitare cosmique : des cordes plutôt que des points",
                        "spoken_text": "Imaginez qu'en zoomant des milliards de fois sur un électron ou un photon, vous ne trouviez pas un point sans dimension, mais une minuscule boucle d'énergie vibrante, comme une corde de guitare. Chaque note vibratoire donne naissance à une particule différente !",
                        "key_points": ["Unification mécanique quantique + relativité", "Une particule = un mode harmonique précis"],
                        "formula_latex": r"S = -T \iint d\tau\, d\sigma \sqrt{-\det(\gamma_{ab})}",
                        "stage": {"kind": "3d_surface", "preset": "adaptive_3d", "title": "Cordes Vibratoires & Variété 3D", "subtitle": "Faites pivoter la scène 3D et variez le mode harmonique n", "params": {"topic": prompt, "mode": 3}, "items": [], "active_index": 0},
                    },
                    {
                        "id": "beat_2",
                        "title": "Exemple concret : harmoniques et masse des particules",
                        "spoken_text": "Prenez une corde de violon : pincée doucement au mode fondamental, elle produit une note grave de faible énergie. Pincée à l'harmonique trois, l'énergie grimpe. En théorie des cordes, cette énergie vibratoire se traduit directement par la masse au carré de la particule.",
                        "key_points": ["Mode N = 1 sans masse → graviton et photon", "Tension T liée à l'échelle de Planck"],
                        "formula_latex": r"M^2 = \frac{1}{\alpha'}(N - a)",
                        "stage": {"kind": "3d_surface", "preset": "adaptive_3d", "title": "Spectre Harmonique 3D", "subtitle": "Harmonique N et variété de Calabi-Yau", "params": {"topic": prompt, "mode": 5}, "items": [], "active_index": 1},
                    },
                    {
                        "id": "beat_3",
                        "title": "Dimensions cachées & bilan",
                        "spoken_text": "Pour que ces vibrations soient mathématiquement cohérentes, l'espace-temps comporte dix dimensions, dont six enroulées en géométries minuscules de Calabi-Yau. Demandez-moi un autre exemple ou testez les curseurs 3D !",
                        "key_points": ["10 dimensions (3+1 visibles + 6 compactifiées)", "Interagissez en direct avec le modèle 3D"],
                        "formula_latex": r"T = \frac{1}{2\pi \alpha'}",
                        "stage": {"kind": "3d_surface", "preset": "adaptive_3d", "title": "Géométrie de Calabi-Yau", "subtitle": "Explorez en 360°", "params": {"topic": prompt, "mode": 4}, "items": [], "active_index": 2},
                    },
                ],
            }
        return {
            "lesson_title": f"Relativité Générale 3D · {prompt[:46]}",
            "subject": "Astrophysique & Relativité",
            "language": lang,
            "scenes": [
                {
                    "id": "beat_1",
                    "title": "La gravité n'est pas une force, c'est une géométrie",
                    "spoken_text": "Oubliez l'image d'une corde invisible tirant la Terre vers le Soleil. Pour Einstein, une masse creuse le tissu de l'espace-temps comme une boule de bowling sur un trampoline. Les planètes et même la lumière suivent simplement le chemin le plus droit dans cet espace courbé !",
                    "key_points": ["La masse courbe l'espace-temps", "La courbure guide le mouvement des planètes et photons"],
                    "formula_latex": r"G_{\mu\nu} + \Lambda g_{\mu\nu} = \frac{8\pi G}{c^4} T_{\mu\nu}",
                    "stage": {"kind": "3d_surface", "preset": "adaptive_3d", "title": "Puits d'Espace-Temps 3D", "subtitle": "Observez le photon dévié autour de la masse M", "params": {"topic": prompt, "mass": 1.8}, "items": [], "active_index": 0},
                },
                {
                    "id": "beat_2",
                    "title": "Exemple concret : pourquoi votre GPS dépend d'Einstein",
                    "spoken_text": "Voici une preuve quotidienne fascinante : les satellites GPS orbitent à vingt mille kilomètres d'altitude, où la gravité est plus faible qu'au sol. Leurs horloges atomiques avancent d'environ quarante-cinq microsecondes par jour ! Sans la formule de dilatation du temps, votre GPS dériverait de plus de dix kilomètres chaque journée.",
                    "key_points": ["Temps plus lent près d'une masse importante", "+38 µs/jour de correction relativiste nette sur GPS"],
                    "formula_latex": r"\Delta \tau = \Delta t \sqrt{1 - \frac{2GM}{r c^2}}",
                    "stage": {"kind": "3d_surface", "preset": "adaptive_3d", "title": "Horizon de Schwarzschild & Géodésique", "subtitle": "Augmentez la masse M pour voir le puits se creuser", "params": {"topic": prompt, "mass": 2.8}, "items": [], "active_index": 1},
                },
                {
                    "id": "beat_3",
                    "title": "Trous noirs et horizon des événements",
                    "spoken_text": "Si toute la masse d'un astre est comprimée sous son rayon de Schwarzschild, la pente de l'espace-temps devient si vertigineuse que même un rayon lumineux ne peut plus remonter : c'est un trou noir. Posez-moi une question pour approfondir !",
                    "key_points": ["Rayon critique proportionnel à la masse M", "Pour le Soleil, r_s vaut environ 3 km"],
                    "formula_latex": r"r_s = \frac{2GM}{c^2}",
                    "stage": {"kind": "3d_surface", "preset": "adaptive_3d", "title": "Horizon Critique 3D", "subtitle": "Manipulez librement la caméra 3D", "params": {"topic": prompt, "mass": 3.4}, "items": [], "active_index": 2},
                },
            ],
        }

    # 1) Physique
    if re.search(r"gravit|orbit|plan[eè]t|pendul|projectile|onde|wave|ressort|spring|newton|physiq|m[eé]caniq|force", low):
        preset = "orbital" if re.search(r"gravit|orbit|plan[eè]t|newton|lune|terre", low) else (
            "pendulum" if "pendul" in low else (
                "wave" if re.search(r"onde|wave|interf", low) else (
                    "spring" if re.search(r"ressort|spring|oscill", low) else "projectile"
                )
            )
        )
        if lang == "en":
            return {
                "lesson_title": f"Interactive Physics · {prompt[:56]}",
                "subject": "Physics",
                "language": "en",
                "scenes": [
                    {
                        "id": "beat_1",
                        "title": "Intuition & Forces at Play",
                        "spoken_text": f"Welcome! Let's explore {prompt} visually. Watch the simulation on stage: every motion emerges from a balance between inertia and restoring or gravitational force.",
                        "key_points": ["Force changes velocity continuously", "Observe live trajectory curvature"],
                        "formula_latex": r"\vec{F} = m\,\vec{a} \quad , \quad F_g = G\,\frac{m_1 m_2}{r^2}",
                        "stage": {"kind": "physics_sim", "preset": preset, "title": "Live Physics Sandbox", "subtitle": "Adjust gravity and velocity sliders in real time", "params": {"gravity": 9.8, "velocity": 18, "angle": 48, "frequency": 1.4}, "items": [], "active_index": 0},
                    },
                    {
                        "id": "beat_2",
                        "title": "Energy Conservation & Equilibrium",
                        "spoken_text": "Notice how kinetic energy and potential energy continuously trade places without disappearing. Try dragging the gravity slider on screen to see how the period and arc respond instantaneously!",
                        "key_points": ["Total mechanical energy stays conserved", "Higher gravity tightens curvature and speeds oscillation"],
                        "formula_latex": r"E_m = E_c + E_p = \frac{1}{2}mv^2 + mgh",
                        "stage": {"kind": "physics_sim", "preset": preset, "title": "Energy Exchange in Motion", "subtitle": "Interactive parameter sweep", "params": {"gravity": 14.5, "velocity": 22, "angle": 55, "frequency": 2.0}, "items": [], "active_index": 1},
                    },
                    {
                        "id": "beat_3",
                        "title": "Concrete Everyday Takeaway",
                        "spoken_text": "From satellites orbiting Earth to engineers designing bridges and rockets, these exact equations predict nature with stunning accuracy. Ask me any follow-up to go even deeper!",
                        "key_points": ["Same physical law scales from apples to galaxies", "Test extreme values directly with the sliders"],
                        "formula_latex": r"v_{\text{orb}} = \sqrt{\frac{GM}{r}}",
                        "stage": {"kind": "physics_sim", "preset": preset, "title": "Real-World Mastery", "subtitle": "Experiment freely on stage", "params": {"gravity": 9.8, "velocity": 20, "angle": 45, "frequency": 1.6}, "items": [], "active_index": 2},
                    },
                ],
            }
        return {
            "lesson_title": f"Physique Interactive · {prompt[:56]}",
            "subject": "Physique",
            "language": "fr",
            "scenes": [
                {
                    "id": "beat_1",
                    "title": "Intuition & Forces en action",
                    "spoken_text": f"Bienvenue ! Explorons ensemble {prompt}. Regardez la simulation sur scène : chaque trajectoire naît de l'équilibre constant entre l'inertie et la force qui attire ou rappelle l'objet.",
                    "key_points": ["La force courbe la trajectoire instant par instant", "Observez les vecteurs vitesse et accélération"],
                    "formula_latex": r"\vec{F} = m\,\vec{a} \quad , \quad F_g = G\,\frac{m_1 m_2}{r^2}",
                    "stage": {"kind": "physics_sim", "preset": preset, "title": "Simulation Physique 60fps", "subtitle": "Ajustez la gravité et la vitesse en direct", "params": {"gravity": 9.8, "velocity": 18, "angle": 48, "frequency": 1.4}, "items": [], "active_index": 0},
                },
                {
                    "id": "beat_2",
                    "title": "Échange d'énergie & Paramètres",
                    "spoken_text": "Observez cet échange permanent entre énergie cinétique et énergie potentielle. Essayez de modifier la gravité avec le curseur : la courbure se resserre et le mouvement s'accélère immédiatement.",
                    "key_points": ["L'énergie mécanique se conserve sans frottement", "Une gravité plus forte augmente la courbure"],
                    "formula_latex": r"E_m = \frac{1}{2}mv^2 + mgh",
                    "stage": {"kind": "physics_sim", "preset": preset, "title": "Conservation de l'Énergie", "subtitle": "Impact direct de la gravité g", "params": {"gravity": 14.5, "velocity": 22, "angle": 55, "frequency": 2.0}, "items": [], "active_index": 1},
                },
                {
                    "id": "beat_3",
                    "title": "Application concrète à retenir",
                    "spoken_text": "Des satellites en orbite autour de la Terre aux trajectoires de fusées, ces mêmes équations permettent de prédire la nature avec une précision remarquable. Posez-moi une question si vous voulez tester un autre cas !",
                    "key_points": ["Une même loi relie chute libre et orbites spatiales", "Expérimentez librement avec les curseurs"],
                    "formula_latex": r"v_{\text{orb}} = \sqrt{\frac{GM}{r}}",
                    "stage": {"kind": "physics_sim", "preset": preset, "title": "Synthèse & Expérimentation", "subtitle": "À vous de manipuler la simulation", "params": {"gravity": 9.8, "velocity": 20, "angle": 45, "frequency": 1.6}, "items": [], "active_index": 2},
                },
            ],
        }

    # 2) Histoire
    if re.search(r"histoir|r[eé]volution|guerre|empire|si[eè]cle|antiquit|moyen [aâ]ge|renaissance|industriel|1789|napoleon|romain|history", low):
        timeline_items = [
            {"year": "1769", "title": "Machine à vapeur (Watt)", "detail": "Mécanisation de l'énergie et essor des premières manufactures.", "impact": "Décollage énergétique"},
            {"year": "1830", "title": "Révolution ferroviaire", "detail": "Les chemins de fer relient bassins miniers, usines et métropoles.", "impact": "Marchés unifiés"},
            {"year": "1870", "title": "Électricité & Acier", "detail": "Deuxième révolution industrielle : moteurs électriques et chimie.", "impact": "Production de masse"},
            {"year": "1914", "title": "Société industrielle moderne", "detail": "Urbanisation rapide, syndicalisme et transformation mondiale.", "impact": "Monde contemporain"},
        ]
        return {
            "lesson_title": f"Fresque Historique · {prompt[:56]}",
            "subject": "Histoire",
            "language": lang,
            "scenes": [
                {
                    "id": "beat_1",
                    "title": "L'étincelle et les origines",
                    "spoken_text": f"Plongeons dans {prompt}. Tout bascule lorsqu'une innovation technique rencontre des transformations économiques profondes, déclenchant une réaction en chaîne irréversible.",
                    "key_points": ["Rupture énergétique et organisationnelle", "Passage d'une économie agraire à l'industrie"],
                    "formula_latex": None,
                    "stage": {"kind": "history_timeline", "title": "Chronologie Interactive", "subtitle": "Les grands points de bascule", "items": timeline_items, "active_index": 0},
                },
                {
                    "id": "beat_2",
                    "title": "Accélération & Bascule",
                    "spoken_text": "Regardez la frise s'illuminer : les transports et les nouvelles infrastructures raccourcissent les distances et redessinent entièrement les villes et le travail quotidien.",
                    "key_points": ["Réseaux de transport et échanges accélérés", "Emergence de nouvelles classes sociales"],
                    "formula_latex": None,
                    "stage": {"kind": "history_timeline", "title": "Accélération & Conséquences", "subtitle": "Chaîne de causes à effets", "items": timeline_items, "active_index": 1},
                },
                {
                    "id": "beat_3",
                    "title": "Héritage contemporain",
                    "spoken_text": "En quelques décennies, ce bouleversement forge les bases de notre monde moderne : urbanisation, progrès technique et nouveaux débats sociaux. Souhaitez-vous zoomer sur une date précise ?",
                    "key_points": ["Héritage durable sur l'économie et la société", "Comprendre les causes éclaire le présent"],
                    "formula_latex": None,
                    "stage": {"kind": "history_timeline", "title": "Héritage & Synthèse", "subtitle": "Du passé au monde actuel", "items": timeline_items, "active_index": 3},
                },
            ],
        }

    # 3) Littérature / Philosophie
    if re.search(r"litt[eé]ratur|roman|po[eé]sie|hugo|moli[eè]re|camus|shakespeare|philosoph|baudelaire|auteur|livre|th[eè]me", low):
        lit_items = [
            {"name": "Protagoniste", "role": "Quête de sens & transformation morale", "color": "#818CF8"},
            {"name": "Tension sociale", "role": "Conflit entre individu et société", "color": "#F472B6"},
            {"name": "Style & Symboles", "role": "Métaphores récurrentes et rythme", "color": "#38BDF8"},
            {"name": "Portée universelle", "role": "Écho philosophique intemporel", "color": "#34D399"},
        ]
        return {
            "lesson_title": f"Atelier Littéraire · {prompt[:56]}",
            "subject": "Littérature",
            "language": lang,
            "scenes": [
                {
                    "id": "beat_1",
                    "title": "Voix, Style & Contexte",
                    "spoken_text": f"Explorons ensemble {prompt}. Une grande œuvre ne se contente pas de raconter une histoire : elle met en scène une tension humaine universelle à travers une langue singulière.",
                    "key_points": ["Ancrage historique et sensibilité de l'auteur", "L'écriture comme miroir critique"],
                    "formula_latex": None,
                    "stage": {"kind": "literature_stage", "title": "Scène Éditoriale", "quote": "Lire, c'est voyager à travers la conscience d'un autre siècle.", "author": "Perspective critique", "work": prompt[:48], "items": lit_items, "active_index": 0},
                },
                {
                    "id": "beat_2",
                    "title": "Constellation des Thèmes",
                    "spoken_text": "Observez comment chaque personnage incarne une idée-force qui répond aux autres. C'est dans ce dialogue de contrastes que naît toute la profondeur émotionnelle du texte.",
                    "key_points": ["Réseau de personnages et thèmes miroirs", "Confrontation des valeurs"],
                    "formula_latex": None,
                    "stage": {"kind": "literature_stage", "title": "Constellation Thématique", "quote": "Chaque figure de l'œuvre éclaire une facette de la condition humaine.", "author": "Analyse structurée", "work": prompt[:48], "items": lit_items, "active_index": 2},
                },
            ],
        }

    # 4) Mathématiques / ML
    if re.search(r"sigmo|logistiq|gradient|d[eé]riv|gauss|probabilit|matrice|vecteur|r[eé]gression|math|fonction|courbe", low):
        preset = "sigmoid" if re.search(r"sigmo|logistiq|logit", low) else ("gaussian" if "gauss" in low else "gradient")
        return {
            "lesson_title": f"Maths Visuelles · {prompt[:56]}",
            "subject": "Mathématiques & IA",
            "language": lang,
            "scenes": [
                {
                    "id": "beat_1",
                    "title": "Intuition Géométrique",
                    "spoken_text": f"Regardons {prompt} avec des yeux géométriques ! Une formule devient limpide dès qu'on observe comment sa courbe réagit quand on fait varier ses paramètres.",
                    "key_points": ["Visualiser la forme avant les calculs", "Chaque paramètre contrôle un mouvement précis"],
                    "formula_latex": r"\sigma(z) = \frac{1}{1 + e^{-(\beta_0 + \beta_1 x)}}" if preset == "sigmoid" else r"\theta_{t+1} = \theta_t - \alpha \nabla J(\theta_t)",
                    "stage": {"kind": "math_curve", "preset": preset, "title": "Courbe Interactive", "subtitle": "Visualisation temps réel 60fps", "params": {"b0": 0, "b1": 1.2, "alpha": 0.25}, "items": [], "active_index": 0},
                },
                {
                    "id": "beat_2",
                    "title": "Dynamique & Optimisation",
                    "spoken_text": "En ajustant la pente ou le taux d'apprentissage, le comportement change radicalement : trop faible, on avance lentement ; bien calibré, on converge avec précision.",
                    "key_points": ["Sensibilité aux hyperparamètres", "Interprétation directe sur le graphique"],
                    "formula_latex": r"\mathcal{L}(\theta) = -\frac{1}{n}\sum [y_i \ln \hat{p}_i + (1-y_i)\ln(1-\hat{p}_i)]",
                    "stage": {"kind": "math_curve", "preset": preset, "title": "Sensibilité & Convergence", "subtitle": "Régime dynamique", "params": {"b0": 0.4, "b1": 2.2, "alpha": 0.45}, "items": [], "active_index": 1},
                },
            ],
        }

    # 5) Général / Informatique / Cours PDF (Concept Flow)
    src_snippet = _strip_markdown_noise(contexts[0].text)[:200] if contexts else f"Exploration structurée et concrète de {prompt}."
    flow_items = [
        {"label": "1. Problème & Entrée", "detail": f"Point de départ concret autour de {prompt[:36]}", "color": "#818CF8"},
        {"label": "2. Mécanisme Clé", "detail": src_snippet[:110], "color": "#38BDF8"},
        {"label": "3. Exemple Concret", "detail": "Mise en application pas à pas sur un cas réel", "color": "#34D399"},
        {"label": "4. Synthèse & Maîtrise", "detail": "Points essentiels et pièges à éviter", "color": "#F472B6"},
    ]
    return {
        "lesson_title": f"Cours Live · {prompt[:56]}",
        "subject": "Sciences & Ingénierie",
        "language": lang,
        "scenes": [
            {
                "id": "beat_1",
                "title": "Vue d'ensemble & Intuition",
                "spoken_text": f"Bonjour ! Décortiquons ensemble {prompt}. L'objectif est de comprendre le mécanisme central en trois étapes claires illustrées sur le schéma interactif.",
                "key_points": ["Comprendre le pourquoi avant les détails", "Vision d'ensemble du flux"],
                "formula_latex": None,
                "stage": {"kind": "concept_flow", "title": "Architecture du Concept", "subtitle": "Étape 1 active", "items": flow_items, "active_index": 0},
            },
            {
                "id": "beat_2",
                "title": "Mécanisme central",
                "spoken_text": f"Passons au cœur du fonctionnement. {src_snippet}",
                "key_points": ["Relation directe entre entrée et sortie", "Ancrage rigoureux sur les concepts clés"],
                "formula_latex": None,
                "stage": {"kind": "concept_flow", "title": "Cœur du Mécanisme", "subtitle": "Étape 2 active", "items": flow_items, "active_index": 1},
            },
            {
                "id": "beat_3",
                "title": "À retenir & Prochaine étape",
                "spoken_text": "Voilà l'essentiel maîtrisé ! N'hésitez pas à m'interrompre à la voix ou au clavier pour un exemple chiffré, une analogie ou une question piège d'examen.",
                "key_points": ["Vérifiez votre compréhension avec un exemple", "Posez une question de suivi à tout moment"],
                "formula_latex": None,
                "stage": {"kind": "concept_flow", "title": "Synthèse & Maîtrise", "subtitle": "Parcours complet", "items": flow_items, "active_index": 3},
            },
        ],
    }


def _sanitize_svg(raw_svg: str) -> Optional[str]:
    """Extrait et nettoie un SVG généré pour garantir un rendu sûr, 1200x700 et sans Markdown brut."""
    m = re.search(r"<svg[\s\S]*?</svg>", raw_svg, re.IGNORECASE)
    if m:
        svg = m.group(0)
    else:
        start = re.search(r"<svg\b", raw_svg, re.IGNORECASE)
        if not start:
            return None
        partial = raw_svg[start.start() :]
        last_close = partial.rfind(">")
        if last_close < 100:
            return None
        svg = partial[: last_close + 1] + "</svg>"
    svg = re.sub(r"<script[\s\S]*?</script>", "", svg, flags=re.IGNORECASE)
    svg = re.sub(r"<foreignObject[\s\S]*?</foreignObject>", "", svg, flags=re.IGNORECASE)
    svg = re.sub(r"\son\w+\s*=\s*(['\"]).*?\1", "", svg, flags=re.IGNORECASE)
    # Nettoie d'éventuels résidus Markdown (**gras**, |---|) à l'intérieur des balises texte
    svg = re.sub(r"\*\*([^*<>]+)\*\*", r"\1", svg)
    svg = re.sub(r"\|[-:\s|]+\|", "", svg)
    if "xmlns=" not in svg:
        svg = svg.replace("<svg", '<svg xmlns="http://www.w3.org/2000/svg"', 1)
    if "viewBox=" not in svg:
        svg = svg.replace("<svg", '<svg viewBox="0 0 1200 700"', 1)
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
    """Génère un schéma vectoriel SVG dark-mode futuriste (1200x700) sans aucun Markdown brut."""
    style_labels = {
        "infographie": "INFOGRAPHIE VECTORIELLE",
        "schema_architecture": "ARCHITECTURE SYSTÈME",
        "mindmap": "CARTE DE CONNAISSANCES",
        "fiche_formules": "FICHE FORMULES & MODÈLE",
    }
    badge = style_labels.get(style, "VISUAL STUDIO")
    clean_topic_raw = _strip_markdown_noise(topic)[:68]
    clean_topic = html.escape(clean_topic_raw)

    colors = ["#818CF8", "#38BDF8", "#34D399", "#F472B6"]
    cards: list[tuple[str, str, str]] = []
    # Utilise uniquement les extraits pertinents fournis (jamais de texte non pertinent hors-sujet)
    for idx, ch in enumerate(contexts[:4]):
        snippet = _strip_markdown_noise(ch.text)
        if len(snippet) < 25:
            continue
        # Extrait une ou deux phrases propres sans couper brutalement au milieu d'un mot
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", snippet) if len(s.strip()) >= 20]
        clean_desc = " ".join(sents[:2])[:175] if sents else snippet[:175]
        title_line = f"Module {idx + 1} · p.{ch.page_number}"
        cards.append((title_line, clean_desc, colors[idx % len(colors)]))

    topic_defaults = [
        ("01 · Définition & Intuition", f"Principes fondateurs et intuition centrale de « {clean_topic_raw[:44]} »."),
        ("02 · Mécanisme & Pipeline", "Flux de transformation des entrées vers la représentation et la décision."),
        ("03 · Formulation & Paramètres", "Relations mathématiques, variables clés et contrôle de la convergence."),
        ("04 · Évaluation & Applications", "Critères de performance, compromis biais-variance et cas concrets."),
    ]
    while len(cards) < 4:
        i = len(cards)
        t, desc = topic_defaults[i % len(topic_defaults)]
        cards.append((t, desc, colors[i % len(colors)]))

    if style == "mindmap":
        node_positions = [(72, 180), (808, 180), (72, 430), (808, 430)]
        nodes_svg: list[str] = []
        for idx, ((title_l, body, col), (nx, ny)) in enumerate(zip(cards, node_positions)):
            anchor_x = nx + 320 if nx < 500 else nx
            anchor_y = ny + 92
            ctrl_x = 600
            lines = _wrap_svg_lines(body, max_chars=38, max_lines=4)
            tspans = "".join(
                f'<tspan x="{nx + 22}" dy="{20 if li > 0 else 0}">{html.escape(ln)}</tspan>'
                for li, ln in enumerate(lines)
            )
            nodes_svg.append(
                f'<path d="M 600 385 Q {ctrl_x} {anchor_y} {anchor_x} {anchor_y}" fill="none" stroke="{col}" stroke-width="2.2" stroke-opacity="0.7" marker-end="url(#arrowHead)"/>'
                f'<rect x="{nx}" y="{ny}" width="320" height="184" rx="20" fill="#12131C" stroke="{col}" stroke-opacity="0.45" stroke-width="1.4"/>'
                f'<circle cx="{nx + 28}" cy="{ny + 34}" r="7" fill="{col}" filter="url(#neonGlow)"/>'
                f'<text x="{nx + 46}" y="{ny + 39}" fill="{col}" font-size="14" font-weight="700">{html.escape(title_l)}</text>'
                f'<text x="{nx + 22}" y="{ny + 74}" fill="#D4D4D8" font-size="13">{tspans}</text>'
            )
        center_lines = _wrap_svg_lines(clean_topic_raw, max_chars=18, max_lines=3)
        center_tspans = "".join(
            f'<tspan x="600" dy="{22 if li > 0 else 0}">{html.escape(ln)}</tspan>'
            for li, ln in enumerate(center_lines)
        )
        body_svg = (
            "".join(nodes_svg)
            + '<circle cx="600" cy="385" r="112" fill="#0E1019" stroke="url(#accentGrad)" stroke-width="2.5" filter="url(#neonGlow)"/>'
            + '<circle cx="600" cy="385" r="98" fill="url(#accentGrad)" opacity="0.14"/>'
            + f'<text x="600" y="{378 - (len(center_lines)-1)*10}" text-anchor="middle" fill="#F8FAFC" font-size="17" font-weight="700">{center_tspans}</text>'
        )
    else:
        positions = [(64, 175), (624, 175), (64, 412), (624, 412)]
        blocks: list[str] = []
        for idx, ((title_l, body, col), (bx, by)) in enumerate(zip(cards, positions)):
            lines = _wrap_svg_lines(body, max_chars=54, max_lines=4)
            tspans = "".join(
                f'<tspan x="{bx + 28}" dy="{21 if li > 0 else 0}">{html.escape(ln)}</tspan>'
                for li, ln in enumerate(lines)
            )
            blocks.append(
                f'<rect x="{bx}" y="{by}" width="512" height="198" rx="20" fill="#12131C" stroke="rgba(255,255,255,0.10)" stroke-width="1.2"/>'
                f'<rect x="{bx}" y="{by + 16}" width="4" height="166" rx="2" fill="{col}" filter="url(#neonGlow)"/>'
                f'<circle cx="{bx + 36}" cy="{by + 38}" r="14" fill="{col}" fill-opacity="0.16" stroke="{col}" stroke-opacity="0.5"/>'
                f'<text x="{bx + 36}" y="{by + 43}" text-anchor="middle" fill="{col}" font-size="12.5" font-weight="700">{idx + 1}</text>'
                f'<text x="{bx + 62}" y="{by + 43}" fill="#F8FAFC" font-size="16" font-weight="700">{html.escape(title_l)}</text>'
                f'<text x="{bx + 28}" y="{by + 82}" fill="#CBD5E1" font-size="13.5">{tspans}</text>'
            )
        # Flèches de flux vectorielles fluides
        blocks.append(
            '<path d="M 576 274 C 594 274, 606 274, 620 274" fill="none" stroke="#818CF8" stroke-width="2.4" marker-end="url(#arrowHead)"/>'
            '<path d="M 880 373 C 880 392, 880 398, 880 408" fill="none" stroke="#38BDF8" stroke-width="2.4" marker-end="url(#arrowHead)"/>'
            '<path d="M 624 511 C 606 511, 594 511, 580 511" fill="none" stroke="#34D399" stroke-width="2.4" marker-end="url(#arrowHead)"/>'
        )
        body_svg = "".join(blocks)

    footer_note = (
        "EduRAG Vector Studio · Ancré dans vos supports de cours"
        if contexts
        else "EduRAG Vector Studio · Diagramme conceptuel IA"
    )
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 700" width="1200" height="700" font-family="-apple-system, BlinkMacSystemFont, Inter, Segoe UI, sans-serif">
  <defs>
    <linearGradient id="bgGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#07080D"/>
      <stop offset="55%" stop-color="#0D0F18"/>
      <stop offset="100%" stop-color="#111322"/>
    </linearGradient>
    <linearGradient id="accentGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#818CF8"/>
      <stop offset="50%" stop-color="#A855F7"/>
      <stop offset="100%" stop-color="#38BDF8"/>
    </linearGradient>
    <radialGradient id="ambientTop" cx="20%" cy="10%" r="55%">
      <stop offset="0%" stop-color="#6366F1" stop-opacity="0.18"/>
      <stop offset="100%" stop-color="#6366F1" stop-opacity="0"/>
    </radialGradient>
    <pattern id="techGrid" width="40" height="40" patternUnits="userSpaceOnUse">
      <path d="M 40 0 L 0 0 0 40" fill="none" stroke="rgba(255,255,255,0.028)" stroke-width="1"/>
    </pattern>
    <filter id="neonGlow" x="-30%" y="-30%" width="160%" height="160%">
      <feGaussianBlur stdDeviation="4" result="blur"/>
      <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
    </filter>
    <marker id="arrowHead" markerWidth="10" markerHeight="10" refX="8" refY="3.5" orient="auto">
      <path d="M0,0 L0,7 L9,3.5 z" fill="#818CF8"/>
    </marker>
  </defs>
  <rect width="1200" height="700" rx="24" fill="url(#bgGrad)"/>
  <rect width="1200" height="700" rx="24" fill="url(#ambientTop)"/>
  <rect width="1200" height="700" rx="24" fill="url(#techGrid)"/>
  <rect x="1.5" y="1.5" width="1197" height="697" rx="22.5" fill="none" stroke="rgba(255,255,255,0.09)" stroke-width="1.5"/>
  <rect x="64" y="42" width="238" height="30" rx="15" fill="rgba(99,102,241,0.16)" stroke="rgba(129,140,248,0.42)"/>
  <text x="183" y="61" text-anchor="middle" fill="#A5B4FC" font-size="11.5" font-weight="700" letter-spacing="1.4">{badge}</text>
  <text x="64" y="122" fill="#F8FAFC" font-size="31" font-weight="700" letter-spacing="-0.6">{clean_topic}</text>
  <line x1="64" y1="144" x2="1136" y2="144" stroke="rgba(255,255,255,0.07)" stroke-width="1"/>
  <text x="1136" y="61" text-anchor="end" fill="#94A3B8" font-size="12.5" font-weight="600">EduRAG Studio · Vector Canvas 2K</text>
  {body_svg}
  <text x="64" y="666" fill="#64748B" font-size="12">{footer_note}</text>
  <text x="1136" y="666" text-anchor="end" fill="#64748B" font-size="12">1200 × 700 · HD SVG</text>
</svg>"""
    b64 = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return {
        "media_type": "image/svg+xml",
        "data_url": f"data:image/svg+xml;base64,{b64}",
        "caption": f"Diagramme vectoriel futuriste ({style}) généré pour « {clean_topic_raw} ».",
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
        tutor_mode: str = "direct",
    ) -> str:
        """Génère une réponse pédagogique sourcée à partir des passages retrouvés."""

    @abstractmethod
    def generate_general_answer(
        self,
        question: str,
        chat_history: Optional[list[dict[str, str]]] = None,
        tutor_mode: str = "direct",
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
        topic: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Extrait l'anatomie interactive des formules mathématiques adaptées au cours ou au sujet actif."""

    @abstractmethod
    def generate_stage(
        self,
        topic: str,
        contexts: list[RetrievedChunk],
        mode: str = "auto",
    ) -> dict[str, Any]:
        """Génère une scène 3D WebGL (Three.js) ou 2D interactive sur mesure pour n'importe quel sujet."""

    @abstractmethod
    def generate_mindmap(
        self,
        contexts: list[RetrievedChunk],
    ) -> dict[str, Any]:
        """Génère un graphe de connaissances interactif (nœuds + arêtes + formules)."""

    @abstractmethod
    def generate_audio_script(
        self,
        contexts: list[RetrievedChunk],
        language: str = "fr",
    ) -> dict[str, Any]:
        """Génère un script de podcast pédagogique à deux voix (Host A & Host B)."""

    @abstractmethod
    def generate_live_lesson(
        self,
        prompt: str,
        contexts: list[RetrievedChunk],
        conversation_history: Optional[list[dict[str, str]]] = None,
        language: str = "fr",
    ) -> dict[str, Any]:
        """Génère une leçon interactive multi-scènes (narration orale + stage visuel synchronisé)."""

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
        tutor_mode: str = "direct",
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
        sys_prompt = SOCRATIC_RAG_SYSTEM_PROMPT if tutor_mode == "socratic" else RAG_SYSTEM_PROMPT
        closing = (
            "Guide l'étudiant étape par étape (indice sourcé + 1-2 questions socratiques ciblées) :"
            if tutor_mode == "socratic"
            else "Réponse pédagogique complète, structurée (LaTeX + courbe interactive si pertinent) et sourcée :"
        )
        prompt = (
            lib_block
            + "Contexte issu des supports de cours :\n\n"
            + "\n\n---\n\n".join(ctx_blocks)
            + f"\n\nQuestion de l'étudiant : {question}\n\n{closing}"
        )
        return self._chat(sys_prompt, prompt, chat_history=chat_history, max_tokens=1800)

    def generate_general_answer(
        self,
        question: str,
        chat_history: Optional[list[dict[str, str]]] = None,
        tutor_mode: str = "direct",
    ) -> str:
        sys_prompt = SOCRATIC_GENERAL_SYSTEM_PROMPT if tutor_mode == "socratic" else GENERAL_TUTOR_SYSTEM_PROMPT
        prompt = (
            f"Question de l'étudiant (mode hors-support opt-in, style={tutor_mode}) : {question}\n\n"
            + ("Guidage socratique étape par étape :" if tutor_mode == "socratic" else "Explication complète de niveau professeur :")
        )
        return self._chat(sys_prompt, prompt, chat_history=chat_history, max_tokens=1900)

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
        topic: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        ctx_blocks = [
            f"[{c.document_title}, p. {c.page_number}]\n{c.text[:950]}"
            for c in contexts[:12]
        ]
        topic_hdr = f"Sujet actif prioritaire : « {topic} ».\n" if topic else ""
        ctx_sec = ("Extraits PDF pertinents :\n\n" + "\n\n---\n\n".join(ctx_blocks)) if ctx_blocks else "Aucun PDF correspondant : génère les formules exactes de référence pour ce sujet."
        prompt = f"{topic_hdr}Extrais/génère les formules clés et leur anatomie complète (paramètres colorés + diagramme SVG sur mesure) :\n\n{ctx_sec}"
        raw = self._chat(FORMULAS_SYSTEM_PROMPT, prompt, max_tokens=3200)
        return _parse_formulas_json(raw)

    def generate_stage(
        self,
        topic: str,
        contexts: list[RetrievedChunk],
        mode: str = "auto",
    ) -> dict[str, Any]:
        ctx_sec = "\n---\n".join(f"[{c.document_title}, p. {c.page_number}]\n{c.text[:500]}" for c in contexts[:4])
        prompt = f"Sujet : « {topic} » | Mode souhaité : {mode}.\nContexte optionnel :\n{ctx_sec}\nGénère le JSON complet avec scene_code Three.js/Canvas interactif."
        raw = self._chat(GENERATE_STAGE_SYSTEM_PROMPT, prompt, max_tokens=3400)
        return _parse_stage_json(raw, topic=topic)

    def generate_mindmap(
        self,
        contexts: list[RetrievedChunk],
    ) -> dict[str, Any]:
        ctx_blocks = [f"[{c.document_title}, p. {c.page_number}]\n{c.text[:900]}" for c in contexts[:12]]
        prompt = "Construis un graphe de connaissances interactif (nœuds, formules, prérequis) depuis ces extraits :\n\n" + "\n\n---\n\n".join(ctx_blocks)
        raw = self._chat(MINDMAP_SYSTEM_PROMPT, prompt, max_tokens=2800)
        return _parse_mindmap_json(raw)

    def generate_audio_script(
        self,
        contexts: list[RetrievedChunk],
        language: str = "fr",
    ) -> dict[str, Any]:
        ctx_blocks = [f"[{c.document_title}, p. {c.page_number}]\n{c.text[:900]}" for c in contexts[:12]]
        prompt = (
            f"Langue demandée : {language}.\n"
            "Crée un podcast pédagogique captivant entre Host A (Alex) et Host B (Maya) basé sur ces extraits :\n\n"
            + "\n\n---\n\n".join(ctx_blocks)
        )
        raw = self._chat(AUDIO_SCRIPT_SYSTEM_PROMPT, prompt, max_tokens=2400)
        return _parse_audio_script_json(raw, language=language)

    def generate_live_lesson(
        self,
        prompt: str,
        contexts: list[RetrievedChunk],
        conversation_history: Optional[list[dict[str, str]]] = None,
        language: str = "fr",
    ) -> dict[str, Any]:
        ctx_block = (
            "Extraits PDF pertinents à intégrer :\n"
            + "\n---\n".join(f"[{c.document_title}, p. {c.page_number}]\n{c.text[:600]}" for c in contexts[:5])
            + "\n\n"
            if contexts
            else ""
        )
        user_p = f"Langue : {language}.\n{ctx_block}Sujet demandé par l'étudiant : {prompt}\nConçois une leçon interactive de 3 à 5 scènes synchronisées (JSON strict)."
        raw = self._chat(LIVE_LESSON_SYSTEM_PROMPT, user_p, chat_history=conversation_history, max_tokens=2800)
        return _parse_live_lesson_json(raw, fallback_lang=language)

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
            resp = None
            for attempt in range(2):
                try:
                    resp = self._call_model(
                        model_name,
                        prompt,
                        max_output_tokens=max_output_tokens,
                        json_mode=json_mode,
                    )
                    break
                except requests.exceptions.RequestException as exc:
                    last_error = f"Gemini erreur réseau ({model_name}): {exc}"
                    logger.warning("Gemini tentative %d échouée sur %s : %s", attempt + 1, model_name, exc)
                    if attempt == 0:
                        continue
            if resp is None:
                if idx + 1 < len(candidates_to_try):
                    continue
                raise RuntimeError(last_error)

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
        tutor_mode: str = "direct",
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
        sys_prompt = SOCRATIC_RAG_SYSTEM_PROMPT if tutor_mode == "socratic" else RAG_SYSTEM_PROMPT
        closing = (
            "Guidage socratique étape par étape (1 indice ancré + citation [Titre, p. X] + 1-2 questions de réflexion ciblées) :"
            if tutor_mode == "socratic"
            else "Réponse pédagogique complète (formules LaTeX exactes, explication des symboles, bloc ```interactive-curve si pertinent, citations [Titre, p. X]) :"
        )
        prompt = (
            f"{sys_prompt}\n\n"
            f"{lib_block}"
            f"{history_block}"
            f"Extraits des supports de cours :\n"
            + "\n\n---\n\n".join(ctx_blocks)
            + f"\n\nQuestion actuelle de l'étudiant : {question}\n"
            + closing
        )
        return self._generate(prompt, max_output_tokens=1900)

    def generate_general_answer(
        self,
        question: str,
        chat_history: Optional[list[dict[str, str]]] = None,
        tutor_mode: str = "direct",
    ) -> str:
        history_block = _format_chat_history(chat_history)
        sys_prompt = SOCRATIC_GENERAL_SYSTEM_PROMPT if tutor_mode == "socratic" else GENERAL_TUTOR_SYSTEM_PROMPT
        closing = (
            "Guidage socratique progressif (indice conceptuel + 1-2 questions guidées) :"
            if tutor_mode == "socratic"
            else "Réponse complète de niveau professeur (avec formules LaTeX, analogie ELI5, exemple concret et bloc ```interactive-curve si mathématique) :"
        )
        prompt = (
            f"{sys_prompt}\n\n"
            f"{history_block}"
            f"Question de l'étudiant : {question}\n\n"
            + closing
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
        topic: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        ctx_blocks = [
            f"[{c.document_title}, p. {c.page_number}]\n{c.text[:950]}"
            for c in contexts[:12]
        ]
        topic_hdr = f"Sujet actif prioritaire : « {topic} ».\n" if topic else ""
        ctx_sec = (
            "Extraits PDF pertinents :\n\n" + "\n\n---\n\n".join(ctx_blocks)
            if ctx_blocks
            else "Aucun PDF correspondant : génère exclusivement les formules exactes de référence pour ce sujet."
        )
        prompt = (
            f"{FORMULAS_SYSTEM_PROMPT}\n\n"
            f"{topic_hdr}"
            f"{ctx_sec}"
        )
        raw = self._generate(prompt, max_output_tokens=6000, json_mode=True)
        return _parse_formulas_json(raw)

    def generate_stage(
        self,
        topic: str,
        contexts: list[RetrievedChunk],
        mode: str = "auto",
    ) -> dict[str, Any]:
        ctx_sec = (
            "Extraits PDF pertinents :\n"
            + "\n---\n".join(f"[{c.document_title}, p. {c.page_number}]\n{c.text[:500]}" for c in contexts[:4])
            + "\n\n"
            if contexts
            else "Aucun PDF correspondant : construis une simulation 3D/2D scientifiquement rigoureuse dédiée uniquement à ce sujet.\n\n"
        )
        prompt = (
            f"{GENERATE_STAGE_SYSTEM_PROMPT}\n\n"
            f"Sujet demandé : « {topic} »\n"
            f"Mode de rendu demandé : {mode} (préfère 3d WebGL si mode=auto et que le sujet bénéficie de la 3D).\n"
            f"{ctx_sec}"
            "Retourne le JSON strict contenant title, subject_domain, render_mode, description, controls, formulas et scene_code :"
        )
        raw = self._generate(prompt, max_output_tokens=6400, json_mode=True)
        return _parse_stage_json(raw, topic=topic)

    def generate_mindmap(
        self,
        contexts: list[RetrievedChunk],
    ) -> dict[str, Any]:
        ctx_blocks = [
            f"[{c.document_title}, p. {c.page_number}]\n{c.text[:900]}"
            for c in contexts[:12]
        ]
        prompt = (
            f"{MINDMAP_SYSTEM_PROMPT}\n\n"
            "Extrais les concepts centraux, sous-concepts, formules et liens prérequis depuis ces extraits :\n\n"
            + "\n\n---\n\n".join(ctx_blocks)
        )
        raw = self._generate(prompt, max_output_tokens=4000, json_mode=True)
        return _parse_mindmap_json(raw)

    def generate_audio_script(
        self,
        contexts: list[RetrievedChunk],
        language: str = "fr",
    ) -> dict[str, Any]:
        ctx_blocks = [
            f"[{c.document_title}, p. {c.page_number}]\n{c.text[:900]}"
            for c in contexts[:12]
        ]
        prompt = (
            f"{AUDIO_SCRIPT_SYSTEM_PROMPT}\n\n"
            f"Langue demandée : {language} ({'français naturel' if language == 'fr' else 'natural engaging English'}).\n"
            "Écris l'épisode audio pédagogique entre Alex (Host A) et Maya (Host B) à partir de ces extraits :\n\n"
            + "\n\n---\n\n".join(ctx_blocks)
        )
        raw = self._generate(prompt, max_output_tokens=3200, json_mode=True)
        return _parse_audio_script_json(raw, language=language)

    def generate_live_lesson(
        self,
        prompt: str,
        contexts: list[RetrievedChunk],
        conversation_history: Optional[list[dict[str, str]]] = None,
        language: str = "fr",
    ) -> dict[str, Any]:
        history_block = _format_chat_history(conversation_history)
        ctx_block = (
            "Relevant uploaded PDF course excerpts (ground your lesson in these where helpful):\n"
            + "\n---\n".join(f"[{c.document_title}, p. {c.page_number}]\n{c.text[:650]}" for c in contexts[:5])
            + "\n\n"
            if contexts
            else "No matching uploaded PDF — teach this subject freely with world-class clarity and accuracy.\n\n"
        )
        full_prompt = (
            f"{LIVE_LESSON_SYSTEM_PROMPT}\n\n"
            f"Target language: {language} ({'warm natural French' if language == 'fr' else 'warm natural English'}).\n"
            f"{history_block}"
            f"{ctx_block}"
            f"Student's live request: {prompt}\n"
            "Return the synchronized 3-to-5-scene interactive lesson JSON:"
        )
        raw = self._generate(full_prompt, max_output_tokens=4500, json_mode=True)
        return _parse_live_lesson_json(raw, fallback_lang=language)

    def _try_nano_banana_image(
        self, topic: str, context_summary: str, style: str
    ) -> Optional[dict[str, str]]:
        """Tente la génération d'image éditoriale Apple Keynote / Kurzgesagt / 3Blue1Brown via Gemini & Imagen."""
        style_desc = _STYLE_DESCRIPTIONS.get(style, _STYLE_DESCRIPTIONS["editorial_3d"])
        grounding_hint = (
            f"Conceptual anchor from course notes (translate into PURE VISUAL METAPHORS, NEVER paste text):\n{context_summary[:600]}\n\n"
            if context_summary
            else "Pure conceptual editorial poster strictly illustrating this topic.\n\n"
        )
        image_prompt = (
            f"Create an award-winning, museum-grade educational editorial poster illustrating: « {topic} ».\n"
            f"Art direction: {style_desc}\n"
            f"{grounding_hint}"
            "STRICT VISUAL QUALITY RULES (Apple Keynote × Kurzgesagt × 3Blue1Brown):\n"
            "- Ultra-clean dark obsidian background (#0B0D14) with generous negative space (at least 40% clean breathing room).\n"
            "- Minimalist isometric 3D or crisp geometric scientific illustration with luminous indigo (#6366F1), cyan (#38BDF8), and emerald (#34D399) rim lighting.\n"
            "- ZERO dense text paragraphs, ZERO clutter, ZERO garbled micro-labels, ZERO bullet lists, ZERO tables.\n"
            "- Include AT MOST 2 to 4 crisp, short, single-word labels (never full sentences) — let pure visual geometry and metaphor tell the entire story."
        )

        # 1) Gemini native image generation models (:generateContent)
        for model_name in self.NANO_BANANA_IMAGE_MODELS:
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model_name}:generateContent?key={self.api_key}"
            )
            logger.info("Nano Banana: appel %s (:generateContent) pour « %s »", model_name, topic[:60])
            try:
                resp = requests.post(
                    url,
                    json={
                        "contents": [{"parts": [{"text": image_prompt}]}],
                        "generationConfig": {
                            "responseModalities": ["IMAGE", "TEXT"],
                        },
                    },
                    timeout=(6, 35),
                )
            except Exception as exc:
                logger.warning("Nano Banana (%s) erreur réseau : %s", model_name, exc)
                continue

            if resp.status_code != 200:
                logger.warning(
                    "Nano Banana (%s) HTTP %s : %s",
                    model_name,
                    resp.status_code,
                    resp.text[:260].replace("\n", " "),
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
                        caption_parts.append(_strip_markdown_noise(part["text"]))

                if img_b64:
                    caption = " ".join(caption_parts).strip()[:260] or f"Infographie Nano Banana ({style}) pour « {topic} »."
                    logger.info("Nano Banana (%s) SUCCÈS (%d car. base64, mime=%s)", model_name, len(img_b64), mime)
                    return {
                        "media_type": "image/png",
                        "data_url": f"data:{mime};base64,{img_b64}",
                        "caption": caption,
                        "engine_label": f"Nano Banana ({model_name})",
                    }
                logger.warning("Nano Banana (%s) HTTP 200 mais aucune image inlineData retournée.", model_name)
            except Exception as exc:
                logger.warning("Nano Banana (%s) parsing réponse échoué : %s", model_name, exc)

        # 2) Imagen 3.0 (:predict) fallback avant SVG futuriste
        imagen_model = "imagen-3.0-generate-002"
        imagen_url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{imagen_model}:predict?key={self.api_key}"
        )
        logger.info("Nano Banana: appel %s (:predict) pour « %s »", imagen_model, topic[:60])
        try:
            resp = requests.post(
                imagen_url,
                json={
                    "instances": [{"prompt": image_prompt}],
                    "parameters": {"sampleCount": 1, "aspectRatio": "16:9"},
                },
                timeout=(6, 35),
            )
            if resp.status_code == 200:
                preds = resp.json().get("predictions") or []
                if preds and preds[0].get("bytesBase64Encoded"):
                    img_b64 = preds[0]["bytesBase64Encoded"]
                    mime = preds[0].get("mimeType") or "image/png"
                    logger.info("Nano Banana (%s) SUCCÈS (%d car. base64)", imagen_model, len(img_b64))
                    return {
                        "media_type": "image/png",
                        "data_url": f"data:{mime};base64,{img_b64}",
                        "caption": f"Visuel HD généré via {imagen_model} ({style}) pour « {topic} ».",
                        "engine_label": f"Nano Banana ({imagen_model})",
                    }
                logger.warning("Nano Banana (%s) HTTP 200 sans bytesBase64Encoded.", imagen_model)
            else:
                logger.warning(
                    "Nano Banana (%s) HTTP %s : %s",
                    imagen_model,
                    resp.status_code,
                    resp.text[:260].replace("\n", " "),
                )
        except Exception as exc:
            logger.warning("Nano Banana (%s) erreur réseau : %s", imagen_model, exc)

        return None

    def _generate_gemini_svg_fallback(
        self, topic: str, context_summary: str, style: str
    ) -> Optional[dict[str, str]]:
        """Génère un schéma vectoriel SVG dark-mode futuriste 1200x700 sur mesure via Gemini."""
        style_desc = _STYLE_DESCRIPTIONS.get(style, _STYLE_DESCRIPTIONS["infographie"])
        ctx_block = (
            f"Relevant course excerpts to reflect accurately:\n{context_summary}\n\n"
            if context_summary
            else "No course PDF matches this topic — generate a self-contained, accurate educational diagram strictly about the requested topic. NEVER reference unrelated documents.\n\n"
        )
        svg_prompt = (
            f"Create a sleek, futuristic dark-mode custom SVG diagram (EXACT attributes: viewBox=\"0 0 1200 700\" width=\"1200\" height=\"700\") "
            f"explaining: « {topic} ».\n"
            f"Style: {style_desc} (Apple Vision Pro × 3Blue1Brown aesthetic).\n"
            f"{ctx_block}"
            "MANDATORY RULES:\n"
            "1. Output ONLY raw valid <svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 1200 700\" width=\"1200\" height=\"700\">...</svg> — NO markdown fences, NO commentary.\n"
            "2. Keep markup concise (~55-95 lines) so it ALWAYS closes cleanly with </svg>.\n"
            "3. Visual design: dark obsidian canvas (#07080D to #111322), subtle grid, elevated glass cards (#12131C, stroke rgba(255,255,255,0.12)), glowing neon accents (#818CF8, #38BDF8, #34D399, #F472B6, #FBBF24), smooth curved Bézier arrows (<path> + <marker>), glowing vector nodes, and an authentic mini illustration/curve/pipeline tailored to the topic.\n"
            "4. ZERO RAW MARKDOWN: NEVER write `**`, `###`, `|---|`, or raw LaTeX backslashes inside <text>. Use crisp Unicode math (σ, β₀, β₁, Σ, →, ∇) and short non-overlapping lines.\n"
            "5. Never use <script>, <foreignObject>, or external URLs."
        )
        try:
            raw = self._generate(svg_prompt, max_output_tokens=8192)
            clean_svg = _sanitize_svg(raw)
            if clean_svg and len(clean_svg) > 300:
                b64 = base64.b64encode(clean_svg.encode("utf-8")).decode("ascii")
                logger.info("Gemini Vector SVG futuriste généré avec succès (%d octets)", len(clean_svg))
                return {
                    "media_type": "image/svg+xml",
                    "data_url": f"data:image/svg+xml;base64,{b64}",
                    "caption": f"Diagramme vectoriel futuriste ({style}) conçu par Gemini pour « {topic} ».",
                    "engine_label": "Gemini Vector Canvas (SVG 2K)",
                }
            logger.warning("Gemini SVG réponse non-SVG ou tronquée (%d car.), bascule SVG déterministe.", len(raw or ""))
        except Exception as exc:
            logger.warning("Gemini SVG fallback échoué (%s), bascule SVG déterministe 1200x700.", exc)
        return None

    def generate_visual(
        self,
        topic: str,
        contexts: list[RetrievedChunk],
        style: str = "editorial_3d",
    ) -> dict[str, str]:
        context_summary = "\n".join(
            f"- [{c.document_title}, p. {c.page_number}]: {_strip_markdown_noise(c.text)[:340]}"
            for c in contexts[:5]
        )

        # Si l'utilisateur demande explicitement Vector SVG Interactif, passe directement au moteur SVG Gemini 1200x700
        if style != "vector_svg":
            nano = self._try_nano_banana_image(topic, context_summary, style)
            if nano:
                return nano

        # Fallback (ou mode direct vector_svg) : diagramme SVG dark-mode futuriste 1200x700 conçu par Gemini
        svg_res = self._generate_gemini_svg_fallback(topic, context_summary, style)
        if svg_res:
            return svg_res

        # Fallback ultime déterministe garanti 100 % (sans Markdown brut)
        return build_deterministic_svg_visual(topic, contexts, style=style)


class OllamaLLMProvider(LLMProvider):
    """Fournisseur LLM 100 % local via Ollama (avec bascule optionnelle sur un modèle de base)."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        fallback_model: Optional[str] = None,
        temperature: float = 0.15,
        timeout: int = 150,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.fallback_model = fallback_model if fallback_model and fallback_model != model else None
        self.temperature = temperature
        self.timeout = max(int(timeout), 120)
        self.name = f"ollama:{model}"

    def _post_chat(
        self, model_name: str, messages: list[dict[str, str]], max_tokens: int
    ) -> str:
        resp = requests.post(
            f"{self.base_url}/api/chat",
            json={
                "model": model_name,
                "stream": False,
                "options": {"temperature": self.temperature, "num_predict": max_tokens},
                "messages": messages,
            },
            timeout=(5, self.timeout),
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"].strip()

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
        try:
            self.name = f"ollama:{self.model}"
            return self._post_chat(self.model, messages, max_tokens)
        except Exception as primary_exc:
            if self.fallback_model:
                logger.warning(
                    "Modèle Ollama '%s' indisponible (%s), tentative sur le modèle de base '%s'.",
                    self.model,
                    primary_exc,
                    self.fallback_model,
                )
                content = self._post_chat(self.fallback_model, messages, max_tokens)
                self.name = f"ollama:{self.fallback_model}"
                return content
            raise

    def generate_rag_answer(
        self,
        question: str,
        contexts: list[RetrievedChunk],
        available_documents: Optional[list[str]] = None,
        chat_history: Optional[list[dict[str, str]]] = None,
        tutor_mode: str = "direct",
    ) -> str:
        ctx_blocks = [
            f"[{c.document_title}, p. {c.page_number}]\n{c.text}" for c in contexts
        ]
        lib_block = (
            "Documents disponibles :\n- " + "\n- ".join(available_documents) + "\n\n"
            if available_documents
            else ""
        )
        sys_prompt = SOCRATIC_RAG_SYSTEM_PROMPT if tutor_mode == "socratic" else RAG_SYSTEM_PROMPT
        prompt = lib_block + "Contexte :\n" + "\n\n".join(ctx_blocks) + f"\n\nQuestion : {question}"
        return self._chat(sys_prompt, prompt, chat_history=chat_history, max_tokens=1800)

    def generate_general_answer(
        self,
        question: str,
        chat_history: Optional[list[dict[str, str]]] = None,
        tutor_mode: str = "direct",
    ) -> str:
        sys_prompt = SOCRATIC_GENERAL_SYSTEM_PROMPT if tutor_mode == "socratic" else GENERAL_TUTOR_SYSTEM_PROMPT
        prompt = f"Question de l'étudiant (hors-support opt-in, mode={tutor_mode}) : {question}"
        return self._chat(sys_prompt, prompt, chat_history=chat_history, max_tokens=1900)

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
        topic: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        ctx_blocks = [
            f"[{c.document_title}, p. {c.page_number}]\n{c.text[:800]}"
            for c in contexts[:10]
        ]
        topic_hdr = f"Sujet : {topic}.\n" if topic else ""
        prompt = (
            f"{topic_hdr}Extrais/génère les formules mathématiques clés et leur anatomie interactive :\n\n"
            + "\n\n---\n\n".join(ctx_blocks)
        )
        raw = self._chat(FORMULAS_SYSTEM_PROMPT, prompt, max_tokens=2800)
        return _parse_formulas_json(raw)

    def generate_stage(
        self,
        topic: str,
        contexts: list[RetrievedChunk],
        mode: str = "auto",
    ) -> dict[str, Any]:
        return build_fallback_stage(topic, contexts, mode=mode)

    def generate_mindmap(
        self,
        contexts: list[RetrievedChunk],
    ) -> dict[str, Any]:
        ctx_blocks = [f"[{c.document_title}, p. {c.page_number}]\n{c.text[:800]}" for c in contexts[:10]]
        prompt = "Construis le graphe de connaissances interactif depuis ces extraits :\n\n" + "\n\n---\n\n".join(ctx_blocks)
        raw = self._chat(MINDMAP_SYSTEM_PROMPT, prompt, max_tokens=2600)
        return _parse_mindmap_json(raw)

    def generate_audio_script(
        self,
        contexts: list[RetrievedChunk],
        language: str = "fr",
    ) -> dict[str, Any]:
        ctx_blocks = [f"[{c.document_title}, p. {c.page_number}]\n{c.text[:800]}" for c in contexts[:10]]
        prompt = f"Langue : {language}. Écris le script podcast à 2 voix depuis ces extraits :\n\n" + "\n\n---\n\n".join(ctx_blocks)
        raw = self._chat(AUDIO_SCRIPT_SYSTEM_PROMPT, prompt, max_tokens=2200)
        return _parse_audio_script_json(raw, language=language)

    def generate_live_lesson(
        self,
        prompt: str,
        contexts: list[RetrievedChunk],
        conversation_history: Optional[list[dict[str, str]]] = None,
        language: str = "fr",
    ) -> dict[str, Any]:
        ctx_block = "\n---\n".join(f"[{c.document_title}, p. {c.page_number}]\n{c.text[:550]}" for c in contexts[:4])
        user_p = f"Langue : {language}.\nContexte optionnel :\n{ctx_block}\nSujet : {prompt}"
        raw = self._chat(LIVE_LESSON_SYSTEM_PROMPT, user_p, chat_history=conversation_history, max_tokens=2600)
        return _parse_live_lesson_json(raw, fallback_lang=language)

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
        tutor_mode: str = "direct",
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
        if tutor_mode == "socratic":
            if is_en:
                return (
                    f"**Socratic Step-by-Step Hint** — Let's break this down together! "
                    f"Start from this key anchor in your slides: *{lead_sent}* [{lead_chunk.document_title}, p. {lead_chunk.page_number}].\n\n"
                    f"**Guiding Question:** Based on this principle, what role do you think each component plays, and what would break if it were missing?"
                )
            return (
                f"**Guidage Socratique (Étape 1)** — Explorons cela ensemble ! "
                f"Voici un premier indice clé tiré de votre support : *{lead_sent}* [{lead_chunk.document_title}, p. {lead_chunk.page_number}].\n\n"
                f"**Piste de réflexion :** À partir de cet élément, quel lien voyez-vous avec votre question et quelle serait selon vous la conséquence principale ?"
            )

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
        tutor_mode: str = "direct",
    ) -> str:
        if tutor_mode == "socratic":
            if _looks_english_query(question):
                return (
                    "**Socratic AI Tutor (Offline Notice)**\n\n"
                    f"Before revealing the full solution for *{question}*, ask yourself: what are the inputs, the mathematical transformation, and the objective being optimized? "
                    "(Configure `GEMINI_API_KEY` for full interactive Socratic dialogue.)"
                )
            return (
                "**Tuteur Socratique Hors-Support (Hors-ligne)**\n\n"
                f"Avant de dévoiler toute la réponse sur *{question}*, demandez-vous : quelles sont les données d'entrée, la transformation appliquée et le critère optimisé ? "
                "(Configurez `GEMINI_API_KEY` pour le guidage socratique complet.)"
            )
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
        topic: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        return build_fallback_formulas(contexts, topic=topic)

    def generate_stage(
        self,
        topic: str,
        contexts: list[RetrievedChunk],
        mode: str = "auto",
    ) -> dict[str, Any]:
        return build_fallback_stage(topic, contexts, mode=mode)

    def generate_mindmap(
        self,
        contexts: list[RetrievedChunk],
    ) -> dict[str, Any]:
        return build_fallback_mindmap(contexts)

    def generate_audio_script(
        self,
        contexts: list[RetrievedChunk],
        language: str = "fr",
    ) -> dict[str, Any]:
        return build_fallback_audio_script(contexts, language=language)

    def generate_live_lesson(
        self,
        prompt: str,
        contexts: list[RetrievedChunk],
        conversation_history: Optional[list[dict[str, str]]] = None,
        language: str = "fr",
    ) -> dict[str, Any]:
        return build_fallback_live_lesson(prompt, contexts, language=language)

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


def check_ollama_availability(
    base_url: str,
    preferred_models: Optional[list[str]] = None,
    timeout: float = 1.5,
) -> dict[str, Any]:
    """Vérifie rapidement si le serveur Ollama local répond et quels modèles sont présents."""
    url = base_url.rstrip("/")
    preferred = [m for m in (preferred_models or []) if m]
    try:
        resp = requests.get(f"{url}/api/tags", timeout=timeout)
        resp.raise_for_status()
        raw_models = resp.json().get("models") or []
        installed = [str(m.get("name", "")).strip() for m in raw_models if m.get("name")]
        matched: Optional[str] = None
        for pref in preferred:
            for inst in installed:
                if inst == pref or inst.startswith(f"{pref}:") or inst.split(":")[0] == pref:
                    matched = inst
                    break
            if matched:
                break
        return {
            "reachable": True,
            "installed_models": installed,
            "matched_model": matched,
        }
    except Exception as exc:
        return {
            "reachable": False,
            "installed_models": [],
            "matched_model": None,
            "error": str(exc),
        }


def create_llm_provider_for_approach(
    settings: Settings,
    approach: Optional[str],
    default_provider: Optional[LLMProvider] = None,
) -> LLMProvider:
    """Résout le fournisseur LLM pour l'architecture Dual-Mode ('gemini' vs 'local')."""
    if not approach:
        return default_provider or create_llm_provider(settings)

    mode = approach.strip().lower()
    if mode == "gemini":
        if settings.gemini_api_key:
            return GeminiLLMProvider(
                api_key=settings.gemini_api_key,
                model=settings.gemini_model,
                temperature=settings.llm_temperature,
                timeout=settings.llm_timeout_seconds,
            )
        if default_provider is not None and default_provider.name.startswith("gemini:"):
            return default_provider
        logger.info("Mode 'gemini' demandé sans GEMINI_API_KEY : bascule extractive hors-ligne.")
        return ExtractiveGroundedLLMProvider()

    if mode == "local":
        status = check_ollama_availability(
            settings.ollama_base_url,
            preferred_models=[settings.ollama_local_model, settings.ollama_base_model],
            timeout=2.0,
        )
        chosen_model = status.get("matched_model") or settings.ollama_local_model
        fallback_model = (
            settings.ollama_base_model
            if chosen_model != settings.ollama_base_model
            else None
        )
        return OllamaLLMProvider(
            base_url=settings.ollama_base_url,
            model=chosen_model,
            fallback_model=fallback_model,
            temperature=settings.llm_temperature,
            timeout=max(settings.ollama_timeout_seconds, 120),
        )

    return default_provider or create_llm_provider(settings)
