"""EduRAG Studio — Interface Streamlit Premium (Dark Glassmorphism & Perplexity-style UX)."""

from __future__ import annotations

import os
from html import escape
from pathlib import Path
from typing import Any, Optional

import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")
API_KEY = os.getenv("API_KEY", "")
SAMPLE_COURSES_DIR = Path(__file__).resolve().parent.parent / "data" / "sample_courses"

st.set_page_config(
    page_title="EduRAG Studio — AI Academic Copilot",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# ULTRA-MODERN DARK GLASSMORPHISM CSS (Linear / Perplexity / Vercel Aesthetic)
# ==============================================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

    :root {
        --bg-main: #070B14;
        --bg-surface: rgba(17, 24, 39, 0.72);
        --bg-surface-solid: #111827;
        --bg-card: rgba(30, 41, 59, 0.45);
        --border-subtle: rgba(148, 163, 184, 0.14);
        --border-glow: rgba(99, 102, 241, 0.45);
        --text-primary: #F8FAFC;
        --text-secondary: #94A3B8;
        --accent-indigo: #6366F1;
        --accent-cyan: #06B6D4;
        --accent-emerald: #10B981;
        --accent-amber: #F59E0B;
        --accent-rose: #F43F5E;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
        color: var(--text-primary);
    }

    /* Fond global avec lueur radiale subtile */
    .stApp {
        background:
            radial-gradient(ellipse 80% 50% at 20% -10%, rgba(99, 102, 241, 0.18), transparent 60%),
            radial-gradient(ellipse 60% 45% at 85% 0%, rgba(6, 182, 212, 0.14), transparent 55%),
            linear-gradient(180deg, #070B14 0%, #0B1120 100%) !important;
    }

    /* Nettoyage chrome Streamlit par défaut */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    header[data-testid="stHeader"] {
        background: rgba(7, 11, 20, 0.65) !important;
        backdrop-filter: blur(12px);
        border-bottom: 1px solid var(--border-subtle);
    }

    /* Sidebar Glass */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(11, 17, 32, 0.96) 0%, rgba(7, 11, 20, 0.98) 100%) !important;
        border-right: 1px solid var(--border-subtle) !important;
    }

    /* Logo & Brand Sidebar */
    .brand-box {
        padding: 1rem 1rem 0.9rem 1rem;
        border-radius: 14px;
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.18) 0%, rgba(6, 182, 212, 0.10) 100%);
        border: 1px solid rgba(99, 102, 241, 0.28);
        margin-bottom: 1rem;
    }
    .brand-title {
        font-size: 1.25rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        background: linear-gradient(90deg, #FFFFFF 0%, #A5B4FC 55%, #67E8F9 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .brand-sub {
        font-size: 0.76rem;
        color: #94A3B8;
        margin-top: 0.2rem;
    }

    /* Status Pill avec point animé */
    @keyframes pulse-dot {
        0%, 100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7); }
        50% { box-shadow: 0 0 0 6px rgba(16, 185, 129, 0); }
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 6px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        width: 100%;
        justify-content: center;
        margin-bottom: 0.75rem;
    }
    .status-online {
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(16, 185, 129, 0.35);
        color: #34D399;
    }
    .status-offline {
        background: rgba(244, 63, 94, 0.14);
        border: 1px solid rgba(244, 63, 94, 0.4);
        color: #FB7185;
    }
    .dot-live {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #10B981;
        animation: pulse-dot 2s infinite;
    }

    /* Hero Banner */
    .hero-banner {
        position: relative;
        overflow: hidden;
        padding: 1.6rem 2rem;
        border-radius: 18px;
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.75) 0%, rgba(15, 23, 42, 0.88) 100%);
        border: 1px solid rgba(99, 102, 241, 0.28);
        box-shadow: 0 20px 50px -20px rgba(0, 0, 0, 0.75), inset 0 1px 0 rgba(255, 255, 255, 0.06);
        margin-bottom: 1.35rem;
    }
    .hero-eyebrow {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: #67E8F9;
        background: rgba(6, 182, 212, 0.12);
        border: 1px solid rgba(6, 182, 212, 0.3);
        padding: 3px 10px;
        border-radius: 999px;
        margin-bottom: 0.6rem;
    }
    .hero-title {
        margin: 0;
        font-size: 1.85rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        background: linear-gradient(95deg, #FFFFFF 0%, #E0E7FF 50%, #67E8F9 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-desc {
        margin: 0.4rem 0 0 0;
        color: #94A3B8;
        font-size: 0.95rem;
        max-width: 760px;
    }

    /* KPI Glass Cards */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.9rem;
        margin-bottom: 1.3rem;
    }
    .kpi-card {
        background: var(--bg-surface);
        backdrop-filter: blur(12px);
        border: 1px solid var(--border-subtle);
        border-radius: 14px;
        padding: 0.95rem 1.15rem;
        transition: transform 0.18s ease, border-color 0.18s ease;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        border-color: var(--border-glow);
    }
    .kpi-label {
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        font-weight: 600;
    }
    .kpi-value {
        font-size: 1.5rem;
        font-weight: 800;
        color: #F8FAFC;
        margin-top: 0.25rem;
        letter-spacing: -0.02em;
    }
    .kpi-sub {
        font-size: 0.75rem;
        color: #67E8F9;
        margin-top: 0.15rem;
        font-family: 'JetBrains Mono', monospace;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }

    /* Badges de confiance & métadonnées */
    .meta-row {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 8px;
        margin-top: 0.65rem;
        margin-bottom: 0.4rem;
    }
    .pill {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        padding: 4px 11px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
    }
    .pill-high {
        background: rgba(16, 185, 129, 0.15);
        color: #34D399;
        border: 1px solid rgba(16, 185, 129, 0.35);
    }
    .pill-medium {
        background: rgba(245, 158, 11, 0.15);
        color: #FBBF24;
        border: 1px solid rgba(245, 158, 11, 0.35);
    }
    .pill-low {
        background: rgba(244, 63, 94, 0.16);
        color: #FB7185;
        border: 1px solid rgba(244, 63, 94, 0.42);
    }
    .pill-neutral {
        background: rgba(148, 163, 184, 0.12);
        color: #CBD5E1;
        border: 1px solid rgba(148, 163, 184, 0.2);
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
    }

    /* Cartes de sources style Perplexity */
    .source-card {
        background: rgba(15, 23, 42, 0.82);
        border: 1px solid rgba(99, 102, 241, 0.22);
        border-left: 3px solid #6366F1;
        border-radius: 12px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.65rem;
    }
    .source-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 10px;
        margin-bottom: 0.35rem;
    }
    .source-title {
        font-weight: 700;
        color: #E0E7FF;
        font-size: 0.88rem;
    }
    .source-score {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.75rem;
        color: #67E8F9;
        background: rgba(6, 182, 212, 0.12);
        padding: 2px 8px;
        border-radius: 999px;
    }
    .score-bar-bg {
        width: 100%;
        height: 4px;
        background: rgba(148, 163, 184, 0.15);
        border-radius: 999px;
        overflow: hidden;
        margin-bottom: 0.5rem;
    }
    .score-bar-fill {
        height: 100%;
        background: linear-gradient(90deg, #6366F1 0%, #06B6D4 100%);
        border-radius: 999px;
    }
    .source-excerpt {
        font-size: 0.84rem;
        color: #CBD5E1;
        line-height: 1.5;
    }

    /* Cartes Documents & Recos */
    .glass-card {
        background: rgba(17, 24, 39, 0.68);
        border: 1px solid var(--border-subtle);
        border-radius: 14px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.8rem;
    }
    .concept-chip {
        display: inline-block;
        padding: 4px 11px;
        margin: 0 6px 6px 0;
        border-radius: 999px;
        background: rgba(99, 102, 241, 0.16);
        border: 1px solid rgba(99, 102, 241, 0.35);
        color: #C7D2FE;
        font-size: 0.78rem;
        font-weight: 600;
    }

    /* Boutons primaires & secondaires */
    .stButton > button {
        border-radius: 10px !important;
        font-weight: 600 !important;
        border: 1px solid rgba(148, 163, 184, 0.2) !important;
        transition: all 0.18s ease !important;
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #6366F1 0%, #0EA5E9 100%) !important;
        border: none !important;
        color: white !important;
        box-shadow: 0 8px 24px -8px rgba(99, 102, 241, 0.75) !important;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        border-color: rgba(99, 102, 241, 0.6) !important;
    }

    /* Chat messages */
    [data-testid="stChatMessage"] {
        background: rgba(17, 24, 39, 0.62) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 14px !important;
        padding: 1rem 1.15rem !important;
        margin-bottom: 0.75rem !important;
    }

    /* Radio navigation sidebar */
    div[role="radiogroup"] > label {
        padding: 0.48rem 0.75rem !important;
        border-radius: 10px !important;
        margin-bottom: 0.25rem !important;
        transition: background 0.15s ease;
    }
    div[role="radiogroup"] > label:hover {
        background: rgba(99, 102, 241, 0.12) !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# CLIENT API REST
# ==============================================================================
def _headers() -> dict[str, str]:
    return {"X-API-Key": API_KEY} if API_KEY else {}


def api_get(path: str, params: Optional[dict[str, Any]] = None) -> Any:
    resp = requests.get(f"{API_BASE_URL}{path}", headers=_headers(), params=params, timeout=30)
    resp.raise_for_status()
    return resp.json()


def api_post(path: str, json_body: Optional[dict[str, Any]] = None, files=None, data=None) -> Any:
    resp = requests.post(
        f"{API_BASE_URL}{path}",
        headers=_headers(),
        json=json_body,
        files=files,
        data=data,
        timeout=90,
    )
    if not resp.ok:
        try:
            detail = resp.json().get("detail", resp.text)
        except Exception:
            detail = resp.text
        raise RuntimeError(f"Erreur API ({resp.status_code}) : {detail}")
    return resp.json()


def api_delete(path: str) -> Any:
    resp = requests.delete(f"{API_BASE_URL}{path}", headers=_headers(), timeout=30)
    resp.raise_for_status()
    return resp.json() if resp.content else None


# ==============================================================================
# COMPOSANTS VISUELS RÉUTILISABLES
# ==============================================================================
def render_meta_pills(level: str, score: float, latency_ms: float, provider: str = "") -> None:
    cfg = {
        "high": ("pill-high", f"● Confiance élevée · {score:.0%}"),
        "medium": ("pill-medium", f"◐ Confiance modérée · {score:.0%}"),
        "low": ("pill-low", f"▲ Incertitude élevée · {score:.0%}"),
    }
    css, label = cfg.get(level, ("pill-medium", f"Score {score:.0%}"))
    provider_html = (
        f'<span class="pill pill-neutral">⚡ {escape(provider)}</span>' if provider else ""
    )
    st.markdown(
        f"""
        <div class="meta-row">
            <span class="pill {css}">{label}</span>
            <span class="pill pill-neutral">⏱ {latency_ms:.0f} ms</span>
            {provider_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sources_panel(sources: list[dict[str, Any]]) -> None:
    if not sources:
        return
    with st.expander(f"🔎 Sources vérifiées ({len(sources)} passages cités)", expanded=False):
        for idx, src in enumerate(sources, start=1):
            pct = max(4, min(100, int(src["similarity_score"] * 100)))
            st.markdown(
                f"""
                <div class="source-card">
                    <div class="source-header">
                        <span class="source-title">[{idx}] {escape(src['document_title'])} · <span style="color:#94A3B8;font-weight:500;">{escape(src['course_name'])} · Page {src['page_number']}</span></span>
                        <span class="source-score">{src['similarity_score']:.0%} match</span>
                    </div>
                    <div class="score-bar-bg">
                        <div class="score-bar-fill" style="width:{pct}%;"></div>
                    </div>
                    <div class="source-excerpt">{escape(src['excerpt'])}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def submit_question(question_text: str, selected_doc_ids: Optional[list[str]], top_k: int) -> None:
    st.session_state.chat_messages.append({"role": "user", "content": question_text})
    payload = {
        "question": question_text,
        "conversation_id": st.session_state.conversation_id,
        "document_ids": selected_doc_ids or None,
        "top_k": top_k,
        "llm_mode": st.session_state.get("llm_mode", "gemini"),
    }
    result = api_post("/questions", json_body=payload)
    st.session_state.conversation_id = result["conversation_id"]
    st.session_state.chat_messages.append(
        {
            "role": "assistant",
            "content": result["answer"],
            "message_id": result["message_id"],
            "confidence_level": result["confidence_level"],
            "confidence_score": result["confidence_score"],
            "uncertainty_warning": result.get("uncertainty_warning"),
            "sources": result.get("sources", []),
            "latency_ms": result["latency_ms"],
            "llm_provider": result.get("llm_provider", ""),
        }
    )


# ==============================================================================
# ÉTAT DE SESSION
# ==============================================================================
if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = None
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []
if "llm_mode" not in st.session_state:
    st.session_state.llm_mode = "gemini"


# ==============================================================================
# SIDEBAR NAVIGATION & HEALTH
# ==============================================================================
with st.sidebar:
    st.markdown(
        """
        <div class="brand-box">
            <div class="brand-title">⚡ EduRAG Studio</div>
            <div class="brand-sub">AI Academic Copilot · Cycle Ingénieur</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigation",
        [
            "💬 Chat RAG",
            "📚 Bibliothèque PDF",
            "✨ Résumés Express",
            "🧭 Recommandations",
            "📊 Historique & Suivi",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("**Approche LLM (Dual-Mode)**")
    st.session_state.llm_mode = st.radio(
        "Approche LLM",
        ["gemini", "local"],
        index=0 if st.session_state.llm_mode == "gemini" else 1,
        format_func=lambda m: (
            "☁️ Cloud · Gemini API" if m == "gemini" else "💻 Local · Qwen2.5-1.5B (Ollama)"
        ),
        label_visibility="collapsed",
    )

    st.markdown("---")
    try:
        health = api_get("/health")
        st.markdown(
            '<div class="status-pill status-online"><span class="dot-live"></span> API FastAPI en ligne</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <div class="glass-card" style="padding:0.75rem 0.9rem; font-size:0.78rem; color:#CBD5E1;">
                <div><strong>Vector DB :</strong> <code>{escape(health['vector_store'])}</code></div>
                <div style="margin-top:4px;"><strong>Embeddings :</strong><br/><code>{escape(health['embedding_provider'].split('/')[-1])}</code></div>
                <div style="margin-top:4px;"><strong>Moteur LLM :</strong><br/><code>{escape(health['llm_provider'])}</code></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            f"[📘 Ouvrir Swagger UI ({API_BASE_URL}/docs)]({API_BASE_URL}/docs)",
        )
    except Exception as exc:
        st.markdown(
            '<div class="status-pill status-offline">● API FastAPI hors ligne</div>',
            unsafe_allow_html=True,
        )
        st.error(f"Lancez d'abord le backend sur `{API_BASE_URL}` :\n`uvicorn src.api.main:app --reload --port 8000`")
        with st.expander("Détail technique"):
            st.code(str(exc))
        st.stop()


# ==============================================================================
# DONNÉES GLOBALES + HERO + KPI STRIP
# ==============================================================================
docs = api_get("/documents")
conversations = api_get("/history/conversations")
doc_map = {f"{d['title']} · {d['course_name']}": d["id"] for d in docs}

st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-eyebrow">Retrieval-Augmented Generation · Zéro Hallucination</div>
        <h1 class="hero-title">Assistant Pédagogique Intelligent</h1>
        <p class="hero-desc">
            Interrogez vos supports de cours PDF en langage naturel, vérifiez chaque citation page par page,
            générez des fiches de révision structurées et obtenez des recommandations ciblées.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="kpi-grid">
        <div class="kpi-card">
            <div class="kpi-label">Supports Indexés</div>
            <div class="kpi-value">{health['indexed_documents']}</div>
            <div class="kpi-sub">Fichiers PDF actifs</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Passages Vectoriels</div>
            <div class="kpi-value">{health['indexed_chunks']}</div>
            <div class="kpi-sub">{escape(health['vector_store'])}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Discussions</div>
            <div class="kpi-value">{len(conversations)}</div>
            <div class="kpi-sub">Historique SQLite</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Moteur IA Actif</div>
            <div class="kpi-value" style="font-size:1.08rem;padding-top:0.32rem;">{escape(health['llm_provider'].split(':')[0])}</div>
            <div class="kpi-sub">{escape(health['embedding_provider'].split('/')[-1][:24])}</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# PAGE 1 : CHAT RAG (PERPLEXITY-STYLE)
# ==============================================================================
if page == "💬 Chat RAG":
    c_filter, c_k, c_new = st.columns([3.2, 1.1, 1.1])
    with c_filter:
        selected_labels = st.multiselect(
            "Périmètre documentaire (vide = toute la bibliothèque)",
            options=list(doc_map.keys()),
            placeholder="Tous les supports de cours indexés",
        )
    with c_k:
        top_k = st.slider("Passages (Top-K)", min_value=1, max_value=8, value=4)
    with c_new:
        st.write("")
        st.write("")
        if st.button("＋ Nouvelle session", use_container_width=True):
            st.session_state.conversation_id = None
            st.session_state.chat_messages = []
            st.rerun()

    selected_ids = [doc_map[lbl] for lbl in selected_labels]

    if not docs:
        st.info(
            "Votre bibliothèque est vide. Rendez-vous dans **📚 Bibliothèque PDF** "
            "(ou cliquez sur *Charger les 3 cours de démo*) pour commencer."
        )
    elif not st.session_state.chat_messages:
        st.markdown("#### 💡 Questions rapides pour tester le pipeline RAG")
        starter_questions = [
            "Quelles sont les quatre couches d'architecture d'une application intelligente ?",
            "Quelles sont les quatre dimensions d'évaluation d'un système RAG ?",
            "Quel est le rôle complémentaire de SQLite et ChromaDB ?",
            "Quelle est la recette du tajine marocain aux pruneaux ? (Test incertitude)",
        ]
        cols = st.columns(2)
        for i, q_text in enumerate(starter_questions):
            clean_q = q_text.replace(" (Test incertitude)", "")
            if cols[i % 2].button(f"⚡ {q_text}", key=f"starter_{i}", use_container_width=True):
                with st.spinner("Recherche vectorielle et synthèse sourcée..."):
                    try:
                        submit_question(clean_q, selected_ids, top_k)
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc))

    # Affichage de la conversation
    for idx, msg in enumerate(st.session_state.chat_messages):
        avatar = "🧑‍🎓" if msg["role"] == "user" else "⚡"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                render_meta_pills(
                    msg.get("confidence_level", "medium"),
                    msg.get("confidence_score", 0.0),
                    msg.get("latency_ms", 0.0),
                    msg.get("llm_provider", ""),
                )
                if msg.get("uncertainty_warning"):
                    st.warning(msg["uncertainty_warning"])
                render_sources_panel(msg.get("sources", []))

                msg_id = msg.get("message_id")
                if msg_id:
                    fb1, fb2, _ = st.columns([0.8, 0.8, 8.4])
                    if fb1.button("👍 Utile", key=f"up_{idx}_{msg_id}"):
                        api_post(f"/history/messages/{msg_id}/feedback", json_body={"rating": 1})
                        st.toast("Merci ! Retour positif enregistré.")
                    if fb2.button("👎 À revoir", key=f"down_{idx}_{msg_id}"):
                        api_post(f"/history/messages/{msg_id}/feedback", json_body={"rating": -1})
                        st.toast("Retour enregistré pour améliorer le RAG.")

    user_prompt = st.chat_input("Posez une question précise sur vos cours...")
    if user_prompt:
        with st.spinner("Recherche sémantique dans ChromaDB et génération sourcée..."):
            try:
                submit_question(user_prompt, selected_ids, top_k)
                st.rerun()
            except Exception as exc:
                st.error(str(exc))


# ==============================================================================
# PAGE 2 : BIBLIOTHÈQUE PDF
# ==============================================================================
elif page == "📚 Bibliothèque PDF":
    col_up, col_demo = st.columns([2.2, 1])

    with col_up:
        st.markdown("### 📥 Importer un support de cours")
        with st.form("upload_pdf_form", clear_on_submit=True):
            c1, c2 = st.columns(2)
            course_name = c1.text_input("Module / Matière", value="Développement d'Applications IA")
            custom_title = c2.text_input("Titre personnalisé (optionnel)")
            uploaded_file = st.file_uploader("Glissez-déposez un fichier PDF", type=["pdf"])
            submitted = st.form_submit_button("⚡ Vectoriser & Indexer", type="primary", use_container_width=True)

            if submitted:
                if not uploaded_file:
                    st.warning("Sélectionnez d'abord un fichier PDF.")
                else:
                    with st.spinner("Extraction, chunking et indexation dans ChromaDB..."):
                        try:
                            res = api_post(
                                "/documents",
                                files={
                                    "file": (
                                        uploaded_file.name,
                                        uploaded_file.getvalue(),
                                        "application/pdf",
                                    )
                                },
                                data={"course_name": course_name, "title": custom_title},
                            )
                            st.success(res["message"])
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc))

    with col_demo:
        st.markdown("### 🚀 Démarrage express")
        st.markdown(
            """
            <div class="glass-card">
                <div style="font-size:0.88rem;color:#CBD5E1;line-height:1.5;">
                    Chargez en un clic les <strong>3 supports de cours ingénieur</strong> prêts pour
                    la démonstration (Architecture RAG, Évaluation ML/RAG, FastAPI & Docker).
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("⚡ Charger les 3 cours de démo", type="primary", use_container_width=True):
            pdfs = sorted(SAMPLE_COURSES_DIR.glob("*.pdf")) if SAMPLE_COURSES_DIR.exists() else []
            if not pdfs:
                st.warning("Aucun PDF trouvé dans `data/sample_courses/`.")
            else:
                added = 0
                skipped = 0
                with st.spinner("Indexation des 3 supports de démonstration..."):
                    for p in pdfs:
                        try:
                            api_post(
                                "/documents",
                                files={"file": (p.name, p.read_bytes(), "application/pdf")},
                                data={"course_name": "Développement d'Applications IA"},
                            )
                            added += 1
                        except RuntimeError as exc:
                            if "409" in str(exc):
                                skipped += 1
                            else:
                                st.error(str(exc))
                st.success(f"{added} cours indexé(s) · {skipped} déjà présent(s).")
                st.rerun()

    st.markdown("---")
    st.markdown(f"### 📂 Supports indexés ({len(docs)})")
    if not docs:
        st.info("Aucun support indexé pour l'instant.")
    else:
        for d in docs:
            size_kb = d["file_size_bytes"] / 1024
            st.markdown(
                f"""
                <div class="glass-card">
                    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
                        <div>
                            <div style="font-size:1.02rem;font-weight:700;color:#F8FAFC;">📄 {escape(d['title'])}</div>
                            <div style="font-size:0.8rem;color:#94A3B8;margin-top:2px;">
                                <code>{escape(d['filename'])}</code> · {escape(d['course_name'])} · {size_kb:.1f} Ko
                            </div>
                        </div>
                        <div style="display:flex;gap:8px;align-items:center;">
                            <span class="pill pill-neutral">{d['page_count']} pages</span>
                            <span class="pill pill-neutral">{d['chunk_count']} chunks</span>
                            <span class="pill pill-neutral">{d['uploaded_at'][:10]}</span>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            a1, a2, _ = st.columns([1.4, 1.1, 5.5])
            if a1.button("👁 Aperçu des chunks", key=f"prev_{d['id']}"):
                detail = api_get(f"/documents/{d['id']}")
                with st.expander(f"Extraits indexés — {d['title']}", expanded=True):
                    for ch in detail["preview_chunks"]:
                        st.markdown(f"**Page {ch['page_number']} · Chunk #{ch['chunk_index']}**")
                        st.caption(ch["text"])
            if a2.button("🗑 Supprimer", key=f"del_{d['id']}"):
                api_delete(f"/documents/{d['id']}")
                st.toast(f"Support « {d['title']} » supprimé.")
                st.rerun()


# ==============================================================================
# PAGE 3 : RÉSUMÉS EXPRESS
# ==============================================================================
elif page == "✨ Résumés Express":
    st.markdown("### ✨ Studio de Synthèse & Fiches de Révision")
    if not docs:
        st.info("Importez au moins un support PDF dans la Bibliothèque pour générer un résumé.")
    else:
        c1, c2 = st.columns([2.6, 1.4])
        chosen_label = c1.selectbox("Support de cours à synthétiser", options=list(doc_map.keys()))
        detail_level = c2.selectbox(
            "Profondeur de la fiche",
            options=["short", "medium", "detailed"],
            index=1,
            format_func=lambda x: {
                "short": "⚡ Synthèse Express (5 points)",
                "medium": "📘 Résumé Standard",
                "detailed": "📚 Fiche de Révision Complète",
            }[x],
        )

        if st.button("✨ Générer la fiche de révision", type="primary"):
            with st.spinner("Analyse complète du document et synthèse..."):
                try:
                    res = api_post(
                        "/summaries",
                        json_body={
                            "document_id": doc_map[chosen_label],
                            "detail_level": detail_level,
                            "llm_mode": st.session_state.get("llm_mode", "gemini"),
                        },
                    )
                    chips_html = "".join(
                        f'<span class="concept-chip">#{escape(k)}</span>'
                        for k in res["key_concepts"]
                    )
                    st.markdown(
                        f"""
                        <div class="glass-card">
                            <div style="font-size:0.78rem;text-transform:uppercase;letter-spacing:0.06em;color:#67E8F9;font-weight:700;margin-bottom:0.5rem;">
                                Notions clés extraites · {res['page_count']} pages · {res['latency_ms']:.0f} ms
                            </div>
                            <div>{chips_html}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.markdown(res["summary"])
                    st.download_button(
                        "⬇️ Télécharger en Markdown (.md)",
                        data=res["summary"],
                        file_name=f"fiche_{res['document_id']}.md",
                        mime="text/markdown",
                    )
                except Exception as exc:
                    st.error(str(exc))


# ==============================================================================
# PAGE 4 : RECOMMANDATIONS
# ==============================================================================
elif page == "🧭 Recommandations":
    st.markdown("### 🧭 Radar de Recommandations Pédagogiques")
    c_topic, c_k = st.columns([3.5, 1])
    topic = c_topic.text_input(
        "Notion ou chapitre à approfondir",
        placeholder="Ex : Validation croisée, chunking & embeddings, codes HTTP FastAPI...",
    )
    top_k_rec = c_k.slider("Résultats", 1, 8, 4)

    if st.button("🔍 Lancer l'analyse sémantique", type="primary") and topic.strip():
        with st.spinner("Exploration vectorielle de vos supports..."):
            try:
                res = api_post(
                    "/recommendations",
                    json_body={"topic": topic.strip(), "top_k": top_k_rec},
                )
                st.info(f"💡 **Plan de révision conseillé :** {res['study_tip']}")
                for idx, rec in enumerate(res["recommendations"], start=1):
                    pct = max(4, min(100, int(rec["relevance_score"] * 100)))
                    st.markdown(
                        f"""
                        <div class="source-card">
                            <div class="source-header">
                                <span class="source-title">#{idx} · {escape(rec['document_title'])} · <span style="color:#94A3B8;font-weight:500;">{escape(rec['course_name'])} · Page {rec['page_number']}</span></span>
                                <span class="source-score">{rec['relevance_score']:.0%} pertinence</span>
                            </div>
                            <div class="score-bar-bg">
                                <div class="score-bar-fill" style="width:{pct}%;"></div>
                            </div>
                            <div style="font-size:0.8rem;color:#A5B4FC;margin-bottom:0.35rem;">{escape(rec['reason'])}</div>
                            <div class="source-excerpt">{escape(rec['excerpt'])}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            except Exception as exc:
                st.error(str(exc))


# ==============================================================================
# PAGE 5 : HISTORIQUE & SUIVI
# ==============================================================================
elif page == "📊 Historique & Suivi":
    st.markdown("### 📊 Historique des Sessions & Suivi Qualité")
    if not conversations:
        st.info("Aucune discussion enregistrée pour le moment. Posez une question dans **💬 Chat RAG**.")
    else:
        for conv in conversations:
            with st.expander(
                f"💬 {conv['title']}  ·  {conv['message_count']} messages  ·  {conv['updated_at'][:16].replace('T', ' ')}"
            ):
                detail = api_get(f"/history/conversations/{conv['id']}")
                for m in detail["messages"]:
                    role_lbl = "🧑‍🎓 Étudiant" if m["role"] == "user" else "⚡ Assistant"
                    st.markdown(f"**{role_lbl}** : {m['content']}")
                    if m.get("confidence_score") is not None:
                        st.caption(
                            f"Confiance : {m['confidence_score']:.0%} · Latence : {m.get('latency_ms', 0):.0f} ms"
                        )
                b1, b2, _ = st.columns([1.8, 1.2, 5])
                if b1.button("↩️ Reprendre dans le Chat", key=f"resume_{conv['id']}", type="primary"):
                    st.session_state.conversation_id = conv["id"]
                    st.session_state.chat_messages = [
                        {
                            "role": m["role"],
                            "content": m["content"],
                            "message_id": m["id"],
                            "confidence_score": m.get("confidence_score") or 0.0,
                            "confidence_level": (
                                "high"
                                if (m.get("confidence_score") or 0) >= 0.45
                                else "medium"
                                if (m.get("confidence_score") or 0) >= 0.22
                                else "low"
                            ),
                            "uncertainty_warning": m.get("uncertainty_warning"),
                            "sources": m.get("sources", []),
                            "latency_ms": m.get("latency_ms") or 0.0,
                        }
                        for m in detail["messages"]
                    ]
                    st.toast("Session rechargée ! Basculez sur 💬 Chat RAG.")
                if b2.button("🗑 Supprimer", key=f"del_conv_{conv['id']}"):
                    api_delete(f"/history/conversations/{conv['id']}")
                    st.rerun()