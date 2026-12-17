"""Tests d'intégration de l'API REST FastAPI (cas normaux, invalides, limites, incertains et sécurité)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from scripts.generate_sample_courses import build_sample_pdfs
from src.api.main import create_app
from src.config import Settings


class TestFastAPI(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="test_rag_api_")
        root = Path(self._tmpdir.name)
        self.pdfs = build_sample_pdfs(root / "samples")
        self.settings = Settings(
            data_dir=root / "data",
            uploads_dir=root / "data" / "uploads",
            sqlite_path=root / "data" / "api_test.db",
            chroma_dir=root / "data" / "chroma",
            embedding_provider="tfidf",
            llm_provider="extractive",
            vector_store_backend="local",
            api_key="secret-test-key",
        )
        self.app = create_app(settings=self.settings)
        self.client = TestClient(self.app)
        self.headers = {"X-API-Key": "secret-test-key"}

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_health_endpoint_is_public(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ok")
        self.assertIn("X-Process-Time-Ms", resp.headers)

    def test_auth_rejects_missing_or_wrong_api_key(self) -> None:
        resp = self.client.get("/documents")
        self.assertEqual(resp.status_code, 401)
        resp_wrong = self.client.get("/documents", headers={"X-API-Key": "wrong"})
        self.assertEqual(resp_wrong.status_code, 401)

    def test_full_end_to_end_workflow(self) -> None:
        # 1. Import PDF valide
        pdf_path = self.pdfs[0]
        with pdf_path.open("rb") as f:
            upload = self.client.post(
                "/documents",
                headers=self.headers,
                files={"file": (pdf_path.name, f, "application/pdf")},
                data={"course_name": "Architecture IA"},
            )
        self.assertEqual(upload.status_code, 201)
        doc_id = upload.json()["document"]["id"]

        # 2. Doublon -> 409 Conflict
        with pdf_path.open("rb") as f:
            dup = self.client.post(
                "/documents",
                headers=self.headers,
                files={"file": (pdf_path.name, f, "application/pdf")},
            )
        self.assertEqual(dup.status_code, 409)

        # 3. Liste & détail
        listed = self.client.get("/documents", headers=self.headers)
        self.assertEqual(listed.status_code, 200)
        self.assertEqual(len(listed.json()), 1)

        detail = self.client.get(f"/documents/{doc_id}", headers=self.headers)
        self.assertEqual(detail.status_code, 200)
        self.assertGreater(len(detail.json()["preview_chunks"]), 0)

        # 4. Question normale -> réponse sourcée
        q_resp = self.client.post(
            "/questions",
            headers=self.headers,
            json={"question": "Quelles sont les quatre couches d'une application intelligente ?"},
        )
        self.assertEqual(q_resp.status_code, 200)
        q_data = q_resp.json()
        self.assertIn(q_data["confidence_level"], ("high", "medium"))
        self.assertGreater(len(q_data["sources"]), 0)
        conv_id = q_data["conversation_id"]
        msg_id = q_data["message_id"]

        # 5. Question hors-corpus -> incertitude signalée
        oos_resp = self.client.post(
            "/questions",
            headers=self.headers,
            json={
                "question": "Comment cuisiner des lasagnes bolognaises au four ?",
                "conversation_id": conv_id,
            },
        )
        self.assertEqual(oos_resp.status_code, 200)
        self.assertEqual(oos_resp.json()["confidence_level"], "low")
        self.assertIsNotNone(oos_resp.json()["uncertainty_warning"])

        # 6. Résumé & recommandations
        sum_resp = self.client.post(
            "/summaries",
            headers=self.headers,
            json={"document_id": doc_id, "detail_level": "medium"},
        )
        self.assertEqual(sum_resp.status_code, 200)
        self.assertGreater(len(sum_resp.json()["key_concepts"]), 0)

        rec_resp = self.client.post(
            "/recommendations",
            headers=self.headers,
            json={"topic": "chunking et embeddings", "top_k": 3},
        )
        self.assertEqual(rec_resp.status_code, 200)
        self.assertGreater(len(rec_resp.json()["recommendations"]), 0)

        # 7. Historique & Feedback
        hist = self.client.get(f"/history/conversations/{conv_id}", headers=self.headers)
        self.assertEqual(hist.status_code, 200)
        self.assertEqual(len(hist.json()["messages"]), 4)

        fb = self.client.post(
            f"/history/messages/{msg_id}/feedback",
            headers=self.headers,
            json={"rating": 1, "comment": "Très clair et bien sourcé"},
        )
        self.assertEqual(fb.status_code, 200)

        # 8. Suppression document
        del_resp = self.client.delete(f"/documents/{doc_id}", headers=self.headers)
        self.assertEqual(del_resp.status_code, 200)
        self.assertEqual(del_resp.json()["deleted_document_id"], doc_id)

    def test_invalid_inputs_and_edge_cases(self) -> None:
        # Fichier non-PDF -> 400
        bad_file = self.client.post(
            "/documents",
            headers=self.headers,
            files={"file": ("notes.txt", b"bonjour", "text/plain")},
        )
        self.assertEqual(bad_file.status_code, 400)

        # PDF vide -> 400
        empty_pdf = self.client.post(
            "/documents",
            headers=self.headers,
            files={"file": ("vide.pdf", b"", "application/pdf")},
        )
        self.assertEqual(empty_pdf.status_code, 400)

        # Question trop courte -> 422 Pydantic
        short_q = self.client.post(
            "/questions", headers=self.headers, json={"question": "ok"}
        )
        self.assertEqual(short_q.status_code, 422)

        # Document inexistant -> 404
        not_found = self.client.delete("/documents/doc_unknown", headers=self.headers)
        self.assertEqual(not_found.status_code, 404)


if __name__ == "__main__":
    unittest.main()
