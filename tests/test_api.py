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

    def test_root_serves_notebook_studio_html(self) -> None:
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("text/html", resp.headers.get("content-type", ""))
        self.assertIn("EduRAG — Notebook Studio", resp.text)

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

    def test_load_samples_and_document_chunks_inspection(self) -> None:
        # 1. Premier chargement des cours de démo -> 3 chargés, 0 ignorés
        first = self.client.post("/documents/load-samples", headers=self.headers)
        self.assertEqual(first.status_code, 200)
        body1 = first.json()
        self.assertGreaterEqual(body1["loaded_count"], 3)
        self.assertEqual(body1["skipped_count"], 0)
        self.assertEqual(len(body1["loaded_documents"]), body1["loaded_count"])

        # 2. Second chargement -> doublons ignorés proprement sans erreur HTTP
        second = self.client.post("/documents/load-samples", headers=self.headers)
        self.assertEqual(second.status_code, 200)
        body2 = second.json()
        self.assertEqual(body2["loaded_count"], 0)
        self.assertEqual(body2["skipped_count"], body1["loaded_count"])

        # 3. Inspection d'un document via GET /documents/{id} -> chunks réels et métadonnées
        doc_id = body1["loaded_documents"][0]["id"]
        detail = self.client.get(f"/documents/{doc_id}", headers=self.headers)
        self.assertEqual(detail.status_code, 200)
        detail_body = detail.json()
        self.assertEqual(detail_body["document"]["id"], doc_id)
        self.assertEqual(len(detail_body["preview_chunks"]), detail_body["document"]["chunk_count"])
        self.assertIn("page_number", detail_body["preview_chunks"][0])
        self.assertIn("text", detail_body["preview_chunks"][0])

        # 4. Le fournisseur d'embeddings est mis en cache sur app.state
        self.assertIs(self.app.state.embedding_provider, self.app.state.rag_service.embeddings)

    def test_opt_in_general_knowledge_quiz_flashcards_and_visual_fallback(self) -> None:
        # Charge les cours de démo pour tester /quiz, /flashcards et /studio/visual
        load_resp = self.client.post("/documents/load-samples", headers=self.headers)
        self.assertEqual(load_resp.status_code, 200)
        doc_ids = [d["id"] for d in load_resp.json()["loaded_documents"]]
        self.assertGreaterEqual(len(doc_ids), 1)

        # 1. Question hors-corpus stricte (allow_general_knowledge=False) -> refusal + uncertainty_flag
        oos_strict = self.client.post(
            "/questions",
            headers=self.headers,
            json={
                "question": "Quelle est la formule de la relativité générale d'Einstein ?",
                "allow_general_knowledge": False,
            },
        )
        self.assertEqual(oos_strict.status_code, 200)
        strict_data = oos_strict.json()
        self.assertEqual(strict_data["confidence_level"], "low")
        self.assertTrue(strict_data["uncertainty_flag"])
        self.assertEqual(strict_data["knowledge_source"], "refusal")

        # 2. Même question avec opt-in explicite (allow_general_knowledge=True)
        oos_optin = self.client.post(
            "/questions",
            headers=self.headers,
            json={
                "question": "Quelle est la formule de la relativité générale d'Einstein ?",
                "conversation_id": strict_data["conversation_id"],
                "allow_general_knowledge": True,
            },
        )
        self.assertEqual(oos_optin.status_code, 200)
        optin_data = oos_optin.json()
        self.assertEqual(optin_data["confidence_level"], "general")
        self.assertFalse(optin_data["uncertainty_flag"])
        self.assertEqual(optin_data["knowledge_source"], "general_ai_opt_in")

        # 3. Quiz dynamique (5 questions + difficulté)
        quiz_resp = self.client.post(
            "/quiz",
            headers=self.headers,
            json={"document_ids": doc_ids[:1], "num_questions": 5, "difficulty": "difficile"},
        )
        self.assertEqual(quiz_resp.status_code, 200)
        quiz_data = quiz_resp.json()
        self.assertEqual(len(quiz_data["questions"]), 5)
        self.assertEqual(quiz_data["difficulty"], "difficile")

        # 4. Flashcards 3D (8 cartes profondes niveau examen)
        fc_resp = self.client.post(
            "/flashcards",
            headers=self.headers,
            json={"document_ids": doc_ids[:1], "num_cards": 8},
        )
        self.assertEqual(fc_resp.status_code, 200)
        fc_cards = fc_resp.json()["cards"]
        self.assertEqual(len(fc_cards), 8)
        self.assertIn("category", fc_cards[0])
        self.assertIn("difficulty", fc_cards[0])
        self.assertIn("question", fc_cards[0])
        self.assertIn("answer", fc_cards[0])
        self.assertIn("key_takeaway", fc_cards[0])

        # 5. Formulaire Interactif (POST /studio/formulas)
        fm_resp = self.client.post(
            "/studio/formulas",
            headers=self.headers,
            json={"document_ids": doc_ids[:1]},
        )
        self.assertEqual(fm_resp.status_code, 200)
        fm_data = fm_resp.json()
        self.assertGreaterEqual(len(fm_data["formulas"]), 3)
        first_fm = fm_data["formulas"][0]
        self.assertIn("formula_latex", first_fm)
        self.assertGreaterEqual(len(first_fm["parameters"]), 1)
        self.assertIn("visual", first_fm)
        self.assertIn("interactive_param", first_fm["visual"])

        # 6. Visual Canvas (Vector Canvas SVG fallback hors-ligne)
        vis_resp = self.client.post(
            "/studio/visual",
            headers=self.headers,
            json={
                "topic": "Architecture 4 couches RAG",
                "document_ids": doc_ids[:1],
                "style": "schema_architecture",
            },
        )
        self.assertEqual(vis_resp.status_code, 200)
        vis_data = vis_resp.json()
        self.assertEqual(vis_data["media_type"], "image/svg+xml")
        self.assertTrue(vis_data["data_url"].startswith("data:image/svg+xml;base64,"))
        self.assertIn("Vector Canvas", vis_data["engine_label"])


if __name__ == "__main__":
    unittest.main()
