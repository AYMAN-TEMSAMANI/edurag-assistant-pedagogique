"""Couche de stockage vectoriel : ChromaDB persistant avec fallback local NumPy/JSON."""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from src.ai.chunker import TextChunk
from src.config import Settings

logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    document_title: str
    course_name: str
    page_number: int
    chunk_index: int
    text: str
    similarity_score: float
    ocr_used: bool = False


class VectorStore(ABC):
    """Interface abstraite pour l'indexation et la recherche vectorielle."""

    backend_name: str = "base"

    @abstractmethod
    def add_chunks(self, chunks: list[TextChunk], embeddings: list[list[float]]) -> int:
        """Indexe des chunks avec leurs vecteurs d'embeddings."""

    @abstractmethod
    def search(
        self,
        query_embedding: list[float],
        top_k: int = 4,
        document_ids: Optional[list[str]] = None,
    ) -> list[RetrievedChunk]:
        """Retourne les top_k passages les plus similaires (similarité cosinus)."""

    @abstractmethod
    def delete_document(self, document_id: str) -> int:
        """Supprime tous les chunks associés à un document."""

    @abstractmethod
    def get_document_chunks(self, document_id: str) -> list[dict[str, Any]]:
        """Récupère les chunks ordonnés d'un document."""


class ChromaVectorStore(VectorStore):
    """Implémentation principale reposant sur ChromaDB persistant (distance cosinus)."""

    def __init__(self, persist_dir: Path, collection_name: str) -> None:
        import chromadb

        self.backend_name = "chromadb"
        persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: list[TextChunk], embeddings: list[list[float]]) -> int:
        if not chunks:
            return 0
        self._collection.upsert(
            ids=[c.chunk_id for c in chunks],
            embeddings=embeddings,
            documents=[c.text for c in chunks],
            metadatas=[
                {
                    "document_id": c.document_id,
                    "document_title": c.document_title,
                    "course_name": c.course_name,
                    "page_number": c.page_number,
                    "chunk_index": c.chunk_index,
                    "ocr_used": bool(getattr(c, "ocr_used", False)),
                }
                for c in chunks
            ],
        )
        return len(chunks)

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 4,
        document_ids: Optional[list[str]] = None,
    ) -> list[RetrievedChunk]:
        count = self._collection.count()
        if count == 0:
            return []

        where_filter: Optional[dict[str, Any]] = None
        if document_ids:
            if len(document_ids) == 1:
                where_filter = {"document_id": document_ids[0]}
            else:
                where_filter = {"document_id": {"$in": document_ids}}

        n_results = min(top_k, count)
        if where_filter is not None:
            filtered = self._collection.get(where=where_filter, include=[])
            filtered_count = len(filtered.get("ids", []))
            if filtered_count == 0:
                return []
            n_results = min(top_k, filtered_count)

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        ids = results.get("ids", [[]])[0]
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]

        retrieved: list[RetrievedChunk] = []
        for cid, text, meta, dist in zip(ids, docs, metas, dists):
            sim = max(0.0, min(1.0, 1.0 - float(dist)))
            retrieved.append(
                RetrievedChunk(
                    chunk_id=cid,
                    document_id=str(meta["document_id"]),
                    document_title=str(meta["document_title"]),
                    course_name=str(meta["course_name"]),
                    page_number=int(meta["page_number"]),
                    chunk_index=int(meta["chunk_index"]),
                    text=str(text),
                    similarity_score=round(sim, 4),
                    ocr_used=bool(meta.get("ocr_used", False)),
                )
            )
        return retrieved

    def delete_document(self, document_id: str) -> int:
        existing = self._collection.get(where={"document_id": document_id}, include=[])
        ids = existing.get("ids", [])
        if ids:
            self._collection.delete(ids=ids)
        return len(ids)

    def get_document_chunks(self, document_id: str) -> list[dict[str, Any]]:
        data = self._collection.get(
            where={"document_id": document_id},
            include=["documents", "metadatas"],
        )
        items: list[dict[str, Any]] = []
        for cid, text, meta in zip(
            data.get("ids", []), data.get("documents", []), data.get("metadatas", [])
        ):
            items.append(
                {
                    "chunk_id": cid,
                    "page_number": int(meta["page_number"]),
                    "chunk_index": int(meta["chunk_index"]),
                    "text": str(text),
                    "ocr_used": bool(meta.get("ocr_used", False)),
                }
            )
        items.sort(key=lambda x: x["chunk_index"])
        return items


class LocalVectorStore(VectorStore):
    """Store vectoriel persistant léger (JSON + similarité cosinus NumPy).

    Utilisé automatiquement lorsque ChromaDB n'est pas installé (ex: tests unitaires légers).
    """

    def __init__(self, persist_dir: Path, collection_name: str) -> None:
        self.backend_name = "local_cosine_store"
        persist_dir.mkdir(parents=True, exist_ok=True)
        self._store_path = persist_dir / f"{collection_name}_local.json"
        self._records: dict[str, dict[str, Any]] = self._load()

    def _load(self) -> dict[str, dict[str, Any]]:
        if not self._store_path.exists():
            return {}
        try:
            return json.loads(self._store_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _save(self) -> None:
        self._store_path.write_text(
            json.dumps(self._records, ensure_ascii=False), encoding="utf-8"
        )

    def add_chunks(self, chunks: list[TextChunk], embeddings: list[list[float]]) -> int:
        if not chunks:
            return 0
        for chunk, emb in zip(chunks, embeddings):
            self._records[chunk.chunk_id] = {
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "document_title": chunk.document_title,
                "course_name": chunk.course_name,
                "page_number": chunk.page_number,
                "chunk_index": chunk.chunk_index,
                "text": chunk.text,
                "ocr_used": bool(getattr(chunk, "ocr_used", False)),
                "embedding": emb,
            }
        self._save()
        return len(chunks)

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 4,
        document_ids: Optional[list[str]] = None,
    ) -> list[RetrievedChunk]:
        candidates = list(self._records.values())
        if document_ids:
            allowed = set(document_ids)
            candidates = [r for r in candidates if r["document_id"] in allowed]
        if not candidates:
            return []

        q = np.array(query_embedding, dtype=np.float32)
        q_norm = float(np.linalg.norm(q))
        if q_norm == 0:
            return []
        q = q / q_norm

        scored: list[tuple[float, dict[str, Any]]] = []
        for rec in candidates:
            v = np.array(rec["embedding"], dtype=np.float32)
            v_norm = float(np.linalg.norm(v))
            sim = float(np.dot(q, v) / v_norm) if v_norm > 0 else 0.0
            sim = max(0.0, min(1.0, sim))
            scored.append((sim, rec))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [
            RetrievedChunk(
                chunk_id=rec["chunk_id"],
                document_id=rec["document_id"],
                document_title=rec["document_title"],
                course_name=rec["course_name"],
                page_number=int(rec["page_number"]),
                chunk_index=int(rec["chunk_index"]),
                text=rec["text"],
                similarity_score=round(sim, 4),
                ocr_used=bool(rec.get("ocr_used", False)),
            )
            for sim, rec in scored[:top_k]
        ]

    def delete_document(self, document_id: str) -> int:
        to_delete = [
            cid for cid, rec in self._records.items() if rec["document_id"] == document_id
        ]
        for cid in to_delete:
            del self._records[cid]
        if to_delete:
            self._save()
        return len(to_delete)

    def get_document_chunks(self, document_id: str) -> list[dict[str, Any]]:
        items = [
            {
                "chunk_id": rec["chunk_id"],
                "page_number": int(rec["page_number"]),
                "chunk_index": int(rec["chunk_index"]),
                "text": rec["text"],
                "ocr_used": bool(rec.get("ocr_used", False)),
            }
            for rec in self._records.values()
            if rec["document_id"] == document_id
        ]
        items.sort(key=lambda x: x["chunk_index"])
        return items


def create_vector_store(settings: Settings) -> VectorStore:
    """Factory instanciant ChromaDB en priorité, sinon le store cosinus local."""
    mode = settings.vector_store_backend.lower()
    if mode in ("auto", "chroma"):
        try:
            return ChromaVectorStore(settings.chroma_dir, settings.chroma_collection)
        except Exception as exc:
            if mode == "chroma":
                logger.warning("ChromaDB indisponible (%s), bascule vers LocalVectorStore.", exc)
            else:
                logger.info("ChromaDB non installé (%s), utilisation de LocalVectorStore.", exc)
    return LocalVectorStore(settings.chroma_dir, settings.chroma_collection)
