"""Tests unitaires de la logique métier RAGService (ingestion, Q&A, incertitude, résumés, recommandations)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts.generate_sample_courses import build_sample_pdfs
from src.config import Settings
from src.services.rag_service import (
    DocumentNotFoundError,
    DuplicateDocumentError,
    RAGService,
)


class TestRAGService(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="test_rag_svc_")
        root = Path(self._tmpdir.name)
        self.sample_dir = root / "samples"
        self.pdfs = build_sample_pdfs(self.sample_dir)

        settings = Settings(
            data_dir=root / "data",
            uploads_dir=root / "data" / "uploads",
            sqlite_path=root / "data" / "test.db",
            chroma_dir=root / "data" / "chroma",
            embedding_provider="tfidf",
            llm_provider="extractive",
            vector_store_backend="local",
        )
        self.service = RAGService(settings)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_ingest_query_summarize_recommend_and_delete(self) -> None:
        pdf = self.pdfs[0]
        doc = self.service.ingest_pdf_bytes(
            filename=pdf.name, content=pdf.read_bytes(), course_name="Module IA"
        )
        self.assertEqual(doc["course_name"], "Module IA")
        self.assertGreater(doc["chunk_count"], 0)

        # Doublon interdit
        with self.assertRaises(DuplicateDocumentError):
            self.service.ingest_pdf_bytes(
                filename=pdf.name, content=pdf.read_bytes(), course_name="Module IA"
            )

        # Question dans le corpus
        ans = self.service.answer_question(
            question="Quel est le principe du RAG et quelles sont ses deux phases ?"
        )
        self.assertIn(ans["confidence_level"], ("high", "medium"))
        self.assertGreater(len(ans["sources"]), 0)
        self.assertIn("[", ans["answer"])

        # Question hors-corpus -> incertitude détectée
        oos = self.service.answer_question(
            question="Quelle est la recette du couscous aux sept légumes ?"
        )
        self.assertEqual(oos["confidence_level"], "low")
        self.assertIsNotNone(oos["uncertainty_warning"])

        # Résumé structuré
        summary = self.service.summarize_document(doc["id"], detail_level="short")
        self.assertGreater(len(summary["summary"]), 40)
        self.assertGreater(len(summary["key_concepts"]), 0)

        # Recommandations
        recs = self.service.recommend_resources("chunking embeddings ChromaDB", top_k=3)
        self.assertGreater(len(recs["recommendations"]), 0)

        # Suppression propre
        deleted = self.service.delete_document(doc["id"])
        self.assertEqual(deleted["deleted_document_id"], doc["id"])
        self.assertEqual(len(self.service.list_documents()), 0)

    def test_delete_missing_document_raises(self) -> None:
        with self.assertRaises(DocumentNotFoundError):
            self.service.delete_document("doc_inexistant")


if __name__ == "__main__":
    unittest.main()
