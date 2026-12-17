"""Couche logique métier : orchestration RAG, gestion documentaire, résumés, recommandations et historique."""

from __future__ import annotations

import hashlib
import logging
import re
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Optional

from src.ai.chunker import chunk_pages
from src.ai.embeddings import (
    FRENCH_STOPWORDS,
    EmbeddingProvider,
    create_embedding_provider,
    normalize_for_lexical,
)
from src.ai.llm import ExtractiveGroundedLLMProvider, LLMProvider, create_llm_provider
from src.ai.pdf_parser import PDFExtractionError, extract_pdf_pages
from src.ai.vector_store import RetrievedChunk, VectorStore, create_vector_store
from src.config import Settings
from src.data.database import SQLiteRepository

logger = logging.getLogger(__name__)


class DuplicateDocumentError(ValueError):
    """Levée lorsqu'un PDF identique (même empreinte SHA-256) est déjà indexé."""


class DocumentNotFoundError(KeyError):
    """Levée lorsqu'un identifiant de document est introuvable."""


class RAGService:
    """Service principal orchestrant l'ensemble des cas d'usage de l'assistant pédagogique."""

    def __init__(
        self,
        settings: Settings,
        repository: Optional[SQLiteRepository] = None,
        embedding_provider: Optional[EmbeddingProvider] = None,
        vector_store: Optional[VectorStore] = None,
        llm_provider: Optional[LLMProvider] = None,
    ) -> None:
        self.settings = settings
        self.settings.ensure_directories()
        self.repo = repository or SQLiteRepository(settings.sqlite_path)
        self.embeddings = embedding_provider or create_embedding_provider(settings)
        self.vector_store = vector_store or create_vector_store(settings)
        self.llm = llm_provider or create_llm_provider(settings)

    # --- Santé & métadonnées système ---

    def get_system_health(self) -> dict[str, Any]:
        doc_count, chunk_count = self.repo.count_documents_and_chunks()
        return {
            "status": "ok",
            "app_name": self.settings.app_name,
            "version": self.settings.app_version,
            "vector_store": self.vector_store.backend_name,
            "embedding_provider": self.embeddings.name,
            "llm_provider": self.llm.name,
            "indexed_documents": doc_count,
            "indexed_chunks": chunk_count,
        }

    # --- Gestion des supports de cours ---

    def ingest_pdf_bytes(
        self,
        *,
        filename: str,
        content: bytes,
        course_name: str = "Général",
        title: Optional[str] = None,
    ) -> dict[str, Any]:
        if not filename.lower().endswith(".pdf"):
            raise ValueError("Seuls les fichiers PDF (.pdf) sont acceptés.")
        if not content:
            raise ValueError("Le fichier PDF envoyé est vide.")

        max_bytes = self.settings.max_upload_size_mb * 1024 * 1024
        if len(content) > max_bytes:
            raise ValueError(
                f"La taille du fichier dépasse la limite autorisée de {self.settings.max_upload_size_mb} Mo."
            )

        file_hash = hashlib.sha256(content).hexdigest()
        existing = self.repo.find_document_by_hash(file_hash)
        if existing:
            raise DuplicateDocumentError(
                f"Ce support est déjà indexé sous l'identifiant {existing['id']} ({existing['title']})."
            )

        doc_id = f"doc_{uuid.uuid4().hex[:10]}"
        safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", Path(filename).name)
        stored_path = self.settings.uploads_dir / f"{doc_id}_{safe_name}"
        stored_path.write_bytes(content)

        try:
            pages = extract_pdf_pages(stored_path)
            doc_title = (title or Path(filename).stem.replace("_", " ")).strip()
            chunks = chunk_pages(
                pages,
                document_id=doc_id,
                document_title=doc_title,
                course_name=course_name.strip() or "Général",
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.chunk_overlap,
            )
            if not chunks:
                raise PDFExtractionError("Aucun segment exploitable n'a pu être généré.")

            vectors = self.embeddings.embed_texts([c.text for c in chunks])
            self.vector_store.add_chunks(chunks, vectors)
        except Exception:
            if stored_path.exists():
                stored_path.unlink(missing_ok=True)
            raise

        return self.repo.create_document(
            doc_id=doc_id,
            filename=Path(filename).name,
            title=doc_title,
            course_name=course_name.strip() or "Général",
            file_hash=file_hash,
            file_path=str(stored_path),
            page_count=len(pages),
            chunk_count=len(chunks),
            file_size_bytes=len(content),
        )

    def list_documents(self) -> list[dict[str, Any]]:
        return self.repo.list_documents()

    def get_document_detail(self, document_id: str) -> dict[str, Any]:
        doc = self.repo.get_document(document_id)
        if not doc:
            raise DocumentNotFoundError(f"Document introuvable : {document_id}")
        chunks = self.vector_store.get_document_chunks(document_id)
        return {"document": doc, "preview_chunks": chunks[:8]}

    def delete_document(self, document_id: str) -> dict[str, Any]:
        doc = self.repo.delete_document(document_id)
        if not doc:
            raise DocumentNotFoundError(f"Document introuvable : {document_id}")
        deleted_chunks = self.vector_store.delete_document(document_id)
        file_path = Path(doc["file_path"])
        if file_path.exists():
            file_path.unlink(missing_ok=True)
        return {
            "message": f"Document « {doc['title']} » supprimé avec succès.",
            "deleted_document_id": document_id,
            "deleted_chunks": deleted_chunks,
        }

    # --- Questions-Réponses RAG avec signalement d'incertitude ---

    def effective_thresholds(self) -> tuple[float, float]:
        """Adapte les seuils de confiance au type d'espace vectoriel (dense neuronal vs hashing)."""
        if self.embeddings.name.startswith("hashing_"):
            return (min(self.settings.min_similarity_threshold, 0.10), min(self.settings.high_confidence_threshold, 0.24))
        return (self.settings.min_similarity_threshold, self.settings.high_confidence_threshold)

    def _compute_confidence(
        self, retrieved: list[RetrievedChunk]
    ) -> tuple[str, float, Optional[str]]:
        if not retrieved:
            return (
                "low",
                0.0,
                "Aucun passage pertinent n'a été trouvé dans les supports de cours indexés.",
            )

        min_th, high_th = self.effective_thresholds()
        best_score = retrieved[0].similarity_score
        top_avg = sum(c.similarity_score for c in retrieved[:2]) / min(2, len(retrieved))
        confidence = round(0.7 * best_score + 0.3 * top_avg, 4)

        if best_score < min_th:
            return (
                "low",
                confidence,
                "Incertitude élevée : la question semble hors périmètre ou insuffisamment couverte par les supports indexés.",
            )
        if best_score < high_th:
            return (
                "medium",
                confidence,
                "Confiance modérée : vérifiez les extraits cités ci-dessous pour confirmer l'exactitude.",
            )
        return ("high", confidence, None)

    def answer_question(
        self,
        *,
        question: str,
        conversation_id: Optional[str] = None,
        document_ids: Optional[list[str]] = None,
        top_k: Optional[int] = None,
    ) -> dict[str, Any]:
        start_time = time.perf_counter()
        clean_q = question.strip()
        if len(clean_q) < 3:
            raise ValueError("La question doit contenir au moins 3 caractères.")

        # Gestion de la conversation dans SQLite
        if conversation_id:
            conv = self.repo.get_conversation(conversation_id)
            if not conv:
                conv = self.repo.create_conversation(title=clean_q, conv_id=conversation_id)
        else:
            conv = self.repo.create_conversation(title=clean_q)
        conv_id = conv["id"]

        self.repo.add_message(conversation_id=conv_id, role="user", content=clean_q)

        k = top_k or self.settings.default_top_k
        query_vec = self.embeddings.embed_query(clean_q)
        retrieved = self.vector_store.search(
            query_embedding=query_vec, top_k=k, document_ids=document_ids
        )

        confidence_level, confidence_score, uncertainty_warning = self._compute_confidence(
            retrieved
        )

        if confidence_level == "low":
            if not retrieved:
                answer = (
                    "Je ne dispose pas encore de supports de cours indexés permettant de répondre "
                    "à cette question. Importez d'abord un document PDF dans la bibliothèque."
                )
            else:
                answer = (
                    "Je ne trouve pas d'information suffisamment fiable dans les supports de cours "
                    "importés pour répondre à cette question sans risquer d'inventer. "
                    "Essayez de reformuler la question ou d'importer le chapitre correspondant."
                )
            used_sources = retrieved[:2]
        else:
            relevant = [
                c
                for c in retrieved
                if c.similarity_score >= self.effective_thresholds()[0] * 0.85
            ] or retrieved[:2]
            try:
                answer = self.llm.generate_rag_answer(clean_q, relevant)
            except Exception as exc:
                logger.warning("Erreur fournisseur LLM (%s), bascule extractive.", exc)
                answer = ExtractiveGroundedLLMProvider().generate_rag_answer(clean_q, relevant)
            used_sources = relevant

        sources_payload = [
            {
                "document_id": c.document_id,
                "document_title": c.document_title,
                "course_name": c.course_name,
                "page_number": c.page_number,
                "chunk_index": c.chunk_index,
                "similarity_score": c.similarity_score,
                "excerpt": c.text[:360] + ("..." if len(c.text) > 360 else ""),
            }
            for c in used_sources
        ]

        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        assistant_msg = self.repo.add_message(
            conversation_id=conv_id,
            role="assistant",
            content=answer,
            sources=sources_payload,
            confidence_score=confidence_score,
            uncertainty_warning=uncertainty_warning,
            latency_ms=latency_ms,
        )

        return {
            "conversation_id": conv_id,
            "message_id": assistant_msg["id"],
            "question": clean_q,
            "answer": answer,
            "confidence_level": confidence_level,
            "confidence_score": confidence_score,
            "uncertainty_warning": uncertainty_warning,
            "sources": sources_payload,
            "latency_ms": latency_ms,
            "llm_provider": self.llm.name,
        }

    # --- Résumés de cours ---

    def _extract_key_concepts(self, text: str, max_concepts: int = 8) -> list[str]:
        tokens = [
            t
            for t in normalize_for_lexical(text).split()
            if len(t) >= 4 and t not in FRENCH_STOPWORDS and not t.isdigit()
        ]
        counts = Counter(tokens)
        return [term for term, _ in counts.most_common(max_concepts)]

    def summarize_document(
        self, document_id: str, detail_level: str = "medium"
    ) -> dict[str, Any]:
        start_time = time.perf_counter()
        doc = self.repo.get_document(document_id)
        if not doc:
            raise DocumentNotFoundError(f"Document introuvable : {document_id}")

        chunks = self.vector_store.get_document_chunks(document_id)
        full_text = "\n\n".join(c["text"] for c in chunks)
        if not full_text.strip():
            raise ValueError("Le document ne contient aucun texte indexé.")

        try:
            summary = self.llm.generate_summary(doc["title"], full_text, detail_level)
        except Exception as exc:
            logger.warning("Erreur LLM résumé (%s), bascule extractive.", exc)
            summary = ExtractiveGroundedLLMProvider().generate_summary(
                doc["title"], full_text, detail_level
            )

        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        return {
            "document_id": doc["id"],
            "document_title": doc["title"],
            "course_name": doc["course_name"],
            "detail_level": detail_level,
            "summary": summary,
            "key_concepts": self._extract_key_concepts(full_text),
            "page_count": doc["page_count"],
            "latency_ms": latency_ms,
        }

    # --- Recommandations de ressources ---

    def recommend_resources(self, topic: str, top_k: int = 5) -> dict[str, Any]:
        start_time = time.perf_counter()
        clean_topic = topic.strip()
        if len(clean_topic) < 2:
            raise ValueError("Le sujet de recommandation doit contenir au moins 2 caractères.")

        query_vec = self.embeddings.embed_query(clean_topic)
        hits = self.vector_store.search(query_embedding=query_vec, top_k=top_k * 2)

        # Déduplication par (document_id, page_number) pour diversifier les recommandations
        seen_pages: set[tuple[str, int]] = set()
        recommendations: list[dict[str, Any]] = []
        for hit in hits:
            key = (hit.document_id, hit.page_number)
            if key in seen_pages:
                continue
            seen_pages.add(key)

            if hit.similarity_score >= self.settings.high_confidence_threshold:
                reason = "Correspondance forte : section principale traitant directement ce concept."
            elif hit.similarity_score >= self.settings.min_similarity_threshold:
                reason = "Ressource complémentaire utile pour approfondir ou contextualiser la notion."
            else:
                reason = "Lien indirect : à consulter en complément si besoin."

            recommendations.append(
                {
                    "document_id": hit.document_id,
                    "document_title": hit.document_title,
                    "course_name": hit.course_name,
                    "page_number": hit.page_number,
                    "relevance_score": hit.similarity_score,
                    "reason": reason,
                    "excerpt": hit.text[:280] + ("..." if len(hit.text) > 280 else ""),
                }
            )
            if len(recommendations) >= top_k:
                break

        if recommendations and recommendations[0]["relevance_score"] >= self.settings.min_similarity_threshold:
            study_tip = (
                f"Commencez par consulter « {recommendations[0]['document_title']} » "
                f"(page {recommendations[0]['page_number']}), puis comparez avec les autres passages recommandés."
            )
        else:
            study_tip = (
                "Aucune ressource fortement alignée n'a été trouvée sur ce thème ; "
                "pensez à importer le support de cours correspondant."
            )

        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        return {
            "topic": clean_topic,
            "recommendations": recommendations,
            "study_tip": study_tip,
            "latency_ms": latency_ms,
        }
