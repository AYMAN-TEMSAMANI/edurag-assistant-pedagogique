"""Interface interactive Streamlit connectée à l'API REST FastAPI (Chapitre 5)."""

from __future__ import annotations

import os
from typing import Any, Optional

import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")
API_KEY = os.getenv("API_KEY", "")

st.set_page_config(
    page_title="EduRAG — Assistant Pédagogique Intelligent",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Style CSS personnalisé ---
st.markdown(
    """
    <style>
    .main-header {
        background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        color: white;
        margin-bottom: 1.2rem;
    }
    .main-header h1 { margin: 0; font-size: 1.75rem; font-weight: 700; }
    .main-header p { margin: 0.35rem 0 0 0; opacity: 0.92; font-size: 0.98rem; }
    .badge-high {
        background-color: #DCFCE7; color: #166534; padding: 3px 10px;
        border-radius: 999px; font-weight: 600; font-size: 0.82rem;
    }
    .badge-medium {
        background-color: #FEF3C7; color: #92400E; padding: 3px 10px;
        border-radius: 999px; font-weight: 600; font-size: 0.82rem;
    }
    .badge-low {
        background-color: #FEE2E2; color: #991B1B; padding: 3px 10px;
        border-radius: 999px; font-weight: 600; font-size: 0.82rem;
    }
    .source-card {
        border-left: 4px solid #2563EB;
        background-color: #F8FAFC;
        padding: 0.75rem 1rem;
        border-radius: 8px;
        margin-bottom: 0.6rem;
        color: #1E293B;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _headers() -> dict[str, str]:
    headers: dict[str, str] = {}
    if API_KEY:
        headers["X-API-Key"] = API_KEY
    return headers


def api_get(path: str, params: Optional[dict[str, Any]] = None) -> Any:
    resp = requests.get(
        f"{API_BASE_URL}{path}", headers=_headers(), params=params, timeout=30
    )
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


def render_confidence_badge(level: str, score: float) -> str:
    labels = {
        "high": ("badge-high", f"Confiance élevée ({score:.0%})"),
        "medium": ("badge-medium", f"Confiance modérée ({score:.0%})"),
        "low": ("badge-low", f"Incertitude élevée ({score:.0%})"),
    }
    css, text = labels.get(level, ("badge-medium", f"Score {score:.0%}"))
    return f'<span class="{css}">{text}</span>'


def render_sources(sources: list[dict[str, Any]]) -> None:
    if not sources:
        return
    with st.expander(f"📚 Sources citées ({len(sources)} passages)", expanded=False):
        for src in sources:
            st.markdown(
                f"""
                <div class="source-card">
                    <strong>{src['document_title']}</strong>
                    — <em>{src['course_name']}</em> · Page {src['page_number']}
                    · Pertinence : <strong>{src['similarity_score']:.0%}</strong><br/>
                    <span style="font-size:0.9rem;">{src['excerpt']}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )


# --- État de session ---
if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = None
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []


# --- Barre latérale ---
with st.sidebar:
    st.markdown("## 🎓 EduRAG Studio")
    st.caption("Assistant Pédagogique Intelligent · Cycle Ingénieur")

    page = st.radio(
        "Navigation",
        [
            "💬 Chat Pédagogique (RAG)",
            "📚 Bibliothèque de Cours",
            "📝 Résumés de Cours",
            "🧭 Recommandations",
            "🕒 Historique & Suivi",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown("### État du système")
    try:
        health = api_get("/health")
        st.success("API FastAPI connectée")
        col1, col2 = st.columns(2)
        col1.metric("Cours PDF", health["indexed_documents"])
        col2.metric("Passages", health["indexed_chunks"])
        st.caption(f"Vector Store : `{health['vector_store']}`")
        st.caption(f"Embeddings : `{health['embedding_provider']}`")
        st.caption(f"LLM : `{health['llm_provider']}`")
    except Exception as exc:
        st.error("API inaccessible")
        st.caption(f"URL : `{API_BASE_URL}`\n\n{exc}")
        st.stop()


# --- En-tête principal ---
st.markdown(
    """
    <div class="main-header">
        <h1>🎓 Assistant Pédagogique Intelligent (RAG)</h1>
        <p>Interrogez vos supports de cours PDF, obtenez des réponses sourcées, des résumés structurés et des recommandations ciblées.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Récupération des documents disponibles
docs = api_get("/documents")
doc_map = {f"{d['title']} ({d['course_name']})": d["id"] for d in docs}


# ==============================================================================
# PAGE 1 : CHAT PÉDAGOGIQUE RAG
# ==============================================================================
if page == "💬 Chat Pédagogique (RAG)":
    col_filter, col_k, col_reset = st.columns([3, 1, 1])
    with col_filter:
        selected_labels = st.multiselect(
            "Filtrer par support de cours (vide = tous les cours)",
            options=list(doc_map.keys()),
        )
    with col_k:
        top_k = st.slider("Passages (top-k)", min_value=1, max_value=8, value=4)
    with col_reset:
        st.write("")
        st.write("")
        if st.button("🔄 Nouvelle discussion", use_container_width=True):
            st.session_state.conversation_id = None
            st.session_state.chat_messages = []
            st.rerun()

    if not docs:
        st.info(
            "Aucun cours n'est encore indexé. Rendez-vous dans **📚 Bibliothèque de Cours** "
            "pour importer votre premier support PDF."
        )

    for idx, msg in enumerate(st.session_state.chat_messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                badge_html = render_confidence_badge(
                    msg.get("confidence_level", "medium"),
                    msg.get("confidence_score", 0.0),
                )
                st.markdown(
                    f"{badge_html} &nbsp; <small>⏱️ {msg.get('latency_ms', 0):.0f} ms</small>",
                    unsafe_allow_html=True,
                )
                if msg.get("uncertainty_warning"):
                    st.warning(msg["uncertainty_warning"])
                render_sources(msg.get("sources", []))

                fb_col1, fb_col2, _ = st.columns([1, 1, 8])
                msg_id = msg.get("message_id")
                if msg_id:
                    if fb_col1.button("👍", key=f"up_{idx}_{msg_id}"):
                        api_post(f"/history/messages/{msg_id}/feedback", json_body={"rating": 1})
                        st.toast("Retour positif enregistré !")
                    if fb_col2.button("👎", key=f"down_{idx}_{msg_id}"):
                        api_post(f"/history/messages/{msg_id}/feedback", json_body={"rating": -1})
                        st.toast("Retour enregistré pour amélioration.")

    prompt = st.chat_input("Posez votre question sur les supports de cours...")
    if prompt:
        st.session_state.chat_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Recherche des passages pertinents et génération sourcée..."):
                try:
                    payload = {
                        "question": prompt,
                        "conversation_id": st.session_state.conversation_id,
                        "document_ids": [doc_map[lbl] for lbl in selected_labels] or None,
                        "top_k": top_k,
                    }
                    result = api_post("/questions", json_body=payload)
                    st.session_state.conversation_id = result["conversation_id"]
                    st.markdown(result["answer"])
                    st.markdown(
                        f"{render_confidence_badge(result['confidence_level'], result['confidence_score'])} "
                        f"&nbsp; <small>⏱️ {result['latency_ms']:.0f} ms · {result['llm_provider']}</small>",
                        unsafe_allow_html=True,
                    )
                    if result.get("uncertainty_warning"):
                        st.warning(result["uncertainty_warning"])
                    render_sources(result.get("sources", []))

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
                        }
                    )
                except Exception as exc:
                    st.error(str(exc))


# ==============================================================================
# PAGE 2 : BIBLIOTHÈQUE DE COURS
# ==============================================================================
elif page == "📚 Bibliothèque de Cours":
    st.subheader("Importer un support de cours (PDF)")
    with st.form("upload_pdf_form", clear_on_submit=True):
        c1, c2 = st.columns(2)
        course_name = c1.text_input("Module / Matière", value="Développement d'Applications IA")
        custom_title = c2.text_input("Titre personnalisé (optionnel)")
        uploaded_file = st.file_uploader("Choisir un fichier PDF", type=["pdf"])
        submitted = st.form_submit_button("📥 Indexer le support", type="primary")

        if submitted:
            if not uploaded_file:
                st.warning("Veuillez sélectionner un fichier PDF.")
            else:
                with st.spinner("Extraction, découpage et indexation vectorielle en cours..."):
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

    st.divider()
    st.subheader(f"Supports indexés ({len(docs)})")
    if not docs:
        st.info("Aucun document dans la bibliothèque.")
    else:
        for d in docs:
            with st.container(border=True):
                c1, c2, c3, c4 = st.columns([4, 2, 2, 1])
                c1.markdown(f"**{d['title']}**  \n`{d['filename']}` · *{d['course_name']}*")
                c2.caption(f"📄 {d['page_count']} pages · 🧩 {d['chunk_count']} chunks")
                c3.caption(f"🕒 {d['uploaded_at'][:19].replace('T', ' ')}")
                if c4.button("🗑️", key=f"del_{d['id']}", help="Supprimer ce support"):
                    api_delete(f"/documents/{d['id']}")
                    st.toast(f"Document « {d['title']} » supprimé.")
                    st.rerun()


# ==============================================================================
# PAGE 3 : RÉSUMÉS DE COURS
# ==============================================================================
elif page == "📝 Résumés de Cours":
    st.subheader("Générer une fiche de synthèse")
    if not docs:
        st.info("Importez d'abord un support PDF pour générer son résumé.")
    else:
        c1, c2 = st.columns([3, 1])
        chosen_label = c1.selectbox("Sélectionner un support", options=list(doc_map.keys()))
        detail_level = c2.selectbox(
            "Niveau de détail",
            options=["short", "medium", "detailed"],
            index=1,
            format_func=lambda x: {
                "short": "Synthèse rapide",
                "medium": "Résumé standard",
                "detailed": "Fiche complète",
            }[x],
        )
        if st.button("✨ Générer le résumé", type="primary"):
            with st.spinner("Génération du résumé pédagogique..."):
                try:
                    res = api_post(
                        "/summaries",
                        json_body={
                            "document_id": doc_map[chosen_label],
                            "detail_level": detail_level,
                        },
                    )
                    st.markdown(res["summary"])
                    st.markdown("**Notions clés identifiées :** " + " · ".join(f"`{k}`" for k in res["key_concepts"]))
                    st.caption(f"⏱️ Généré en {res['latency_ms']:.0f} ms ({res['page_count']} pages analysées)")
                    st.download_button(
                        "⬇️ Télécharger la fiche (.md)",
                        data=res["summary"],
                        file_name=f"resume_{res['document_id']}.md",
                        mime="text/markdown",
                    )
                except Exception as exc:
                    st.error(str(exc))


# ==============================================================================
# PAGE 4 : RECOMMANDATIONS DE RESSOURCES
# ==============================================================================
elif page == "🧭 Recommandations":
    st.subheader("Trouver les meilleurs passages à réviser")
    topic = st.text_input(
        "Notion, chapitre ou difficulté rencontrée",
        placeholder="Ex : Évaluation d'un système RAG, validation croisée, codes HTTP FastAPI...",
    )
    top_k_rec = st.slider("Nombre de ressources à recommander", 1, 8, 4)

    if st.button("🔍 Obtenir des recommandations", type="primary") and topic.strip():
        with st.spinner("Analyse sémantique de vos supports..."):
            try:
                res = api_post(
                    "/recommendations",
                    json_body={"topic": topic.strip(), "top_k": top_k_rec},
                )
                st.info(f"💡 **Conseil de révision :** {res['study_tip']}")
                for idx, rec in enumerate(res["recommendations"], start=1):
                    with st.container(border=True):
                        st.markdown(
                            f"**{idx}. {rec['document_title']}** — *{rec['course_name']}* "
                            f"(Page {rec['page_number']}) · Pertinence : **{rec['relevance_score']:.0%}**"
                        )
                        st.caption(rec["reason"])
                        st.write(rec["excerpt"])
            except Exception as exc:
                st.error(str(exc))


# ==============================================================================
# PAGE 5 : HISTORIQUE & SUIVI
# ==============================================================================
elif page == "🕒 Historique & Suivi":
    st.subheader("Historique des échanges")
    conversations = api_get("/history/conversations")
    if not conversations:
        st.info("Aucune conversation enregistrée pour le moment.")
    else:
        for conv in conversations:
            with st.expander(
                f"💬 {conv['title']} — ({conv['message_count']} messages · {conv['updated_at'][:16].replace('T', ' ')})"
            ):
                detail = api_get(f"/history/conversations/{conv['id']}")
                for m in detail["messages"]:
                    icon = "🧑‍🎓" if m["role"] == "user" else "🤖"
                    st.markdown(f"**{icon} {'Étudiant' if m['role'] == 'user' else 'Assistant'} :** {m['content']}")
                    if m.get("confidence_score") is not None:
                        st.caption(
                            f"Score de confiance : {m['confidence_score']:.0%} · Latence : {m.get('latency_ms', 0):.0f} ms"
                        )
                c1, c2 = st.columns([2, 1])
                if c1.button("↩️ Reprendre dans le chat", key=f"load_{conv['id']}"):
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
                    st.toast("Conversation chargée ! Basculez sur l'onglet Chat Pédagogique.")
                if c2.button("🗑️ Supprimer", key=f"del_conv_{conv['id']}"):
                    api_delete(f"/history/conversations/{conv['id']}")
                    st.rerun()
