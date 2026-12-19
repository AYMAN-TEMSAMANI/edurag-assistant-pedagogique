"""Couche de persistance relationnelle SQLite (documents, conversations, historique, feedbacks)."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator, Optional


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class SQLiteRepository:
    """Gère le schéma SQLite et les opérations CRUD pour l'assistant pédagogique."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    title TEXT NOT NULL,
                    course_name TEXT NOT NULL,
                    file_hash TEXT NOT NULL UNIQUE,
                    file_path TEXT NOT NULL,
                    page_count INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    file_size_bytes INTEGER NOT NULL,
                    uploaded_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    confidence_score REAL,
                    uncertainty_warning TEXT,
                    latency_ms REAL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS feedback (
                    id TEXT PRIMARY KEY,
                    message_id TEXT NOT NULL,
                    rating INTEGER NOT NULL CHECK(rating IN (-1, 1)),
                    comment TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (message_id) REFERENCES messages(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id, created_at);
                """
            )

    # --- Documents ---

    def find_document_by_hash(self, file_hash: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE file_hash = ?", (file_hash,)
            ).fetchone()
            return dict(row) if row else None

    def create_document(
        self,
        *,
        doc_id: str,
        filename: str,
        title: str,
        course_name: str,
        file_hash: str,
        file_path: str,
        page_count: int,
        chunk_count: int,
        file_size_bytes: int,
    ) -> dict[str, Any]:
        uploaded_at = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    id, filename, title, course_name, file_hash, file_path,
                    page_count, chunk_count, file_size_bytes, uploaded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_id,
                    filename,
                    title,
                    course_name,
                    file_hash,
                    file_path,
                    page_count,
                    chunk_count,
                    file_size_bytes,
                    uploaded_at,
                ),
            )
        return self.get_document(doc_id)  # type: ignore[return-value]

    def get_document(self, doc_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
            return dict(row) if row else None

    def list_documents(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents ORDER BY uploaded_at DESC"
            ).fetchall()
            return [dict(r) for r in rows]

    def update_document_stats(
        self, doc_id: str, *, page_count: int, chunk_count: int
    ) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE documents SET page_count = ?, chunk_count = ? WHERE id = ?",
                (page_count, chunk_count, doc_id),
            )
            if cur.rowcount == 0:
                return None
        return self.get_document(doc_id)

    def delete_document(self, doc_id: str) -> Optional[dict[str, Any]]:
        doc = self.get_document(doc_id)
        if not doc:
            return None
        with self._connect() as conn:
            conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        return doc

    def count_documents_and_chunks(self) -> tuple[int, int]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS doc_count, COALESCE(SUM(chunk_count), 0) AS chunk_count FROM documents"
            ).fetchone()
            return int(row["doc_count"]), int(row["chunk_count"])

    # --- Conversations & Historique ---

    def create_conversation(self, title: str, conv_id: Optional[str] = None) -> dict[str, Any]:
        cid = conv_id or f"conv_{uuid.uuid4().hex[:12]}"
        now = _utc_now_iso()
        clean_title = (title.strip()[:80] + "...") if len(title.strip()) > 80 else title.strip()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO conversations (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (cid, clean_title or "Nouvelle discussion", now, now),
            )
        return {
            "id": cid,
            "title": clean_title or "Nouvelle discussion",
            "message_count": 0,
            "created_at": now,
            "updated_at": now,
        }

    def get_conversation(self, conv_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT c.id, c.title, c.created_at, c.updated_at,
                       COUNT(m.id) AS message_count
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.id
                WHERE c.id = ?
                GROUP BY c.id
                """,
                (conv_id,),
            ).fetchone()
            return dict(row) if row else None

    def list_conversations(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT c.id, c.title, c.created_at, c.updated_at,
                       COUNT(m.id) AS message_count
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.id
                GROUP BY c.id
                ORDER BY c.updated_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def delete_conversation(self, conv_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))
            return cur.rowcount > 0

    def add_message(
        self,
        *,
        conversation_id: str,
        role: str,
        content: str,
        sources: Optional[list[dict[str, Any]]] = None,
        confidence_score: Optional[float] = None,
        uncertainty_warning: Optional[str] = None,
        latency_ms: Optional[float] = None,
    ) -> dict[str, Any]:
        msg_id = f"msg_{uuid.uuid4().hex[:12]}"
        now = _utc_now_iso()
        sources_payload = sources or []
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO messages (
                    id, conversation_id, role, content, sources_json,
                    confidence_score, uncertainty_warning, latency_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    msg_id,
                    conversation_id,
                    role,
                    content,
                    json.dumps(sources_payload, ensure_ascii=False),
                    confidence_score,
                    uncertainty_warning,
                    latency_ms,
                    now,
                ),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conversation_id),
            )
        return {
            "id": msg_id,
            "conversation_id": conversation_id,
            "role": role,
            "content": content,
            "sources": sources_payload,
            "confidence_score": confidence_score,
            "uncertainty_warning": uncertainty_warning,
            "latency_ms": latency_ms,
            "created_at": now,
        }

    def get_messages(self, conversation_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM messages
                WHERE conversation_id = ?
                ORDER BY created_at ASC
                """,
                (conversation_id,),
            ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["sources"] = json.loads(item.pop("sources_json") or "[]")
            results.append(item)
        return results

    def add_feedback(
        self, message_id: str, rating: int, comment: Optional[str] = None
    ) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            exists = conn.execute(
                "SELECT id FROM messages WHERE id = ?", (message_id,)
            ).fetchone()
            if not exists:
                return None
            fb_id = f"fb_{uuid.uuid4().hex[:12]}"
            now = _utc_now_iso()
            conn.execute(
                "INSERT INTO feedback (id, message_id, rating, comment, created_at) VALUES (?, ?, ?, ?, ?)",
                (fb_id, message_id, rating, comment, now),
            )
        return {"id": fb_id, "message_id": message_id, "rating": rating, "comment": comment}
