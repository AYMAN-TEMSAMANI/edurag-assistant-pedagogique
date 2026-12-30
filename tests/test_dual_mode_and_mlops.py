"""Tests unitaires hors-ligne pour l'architecture Dual-Mode (Gemini vs Local Fine-tuné) et le pipeline MLOps."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from evaluation.benchmark_approaches import cosine_similarity, rouge_l_f1
from src.ai.llm import (
    ExtractiveGroundedLLMProvider,
    GeminiLLMProvider,
    OllamaLLMProvider,
    create_llm_provider_for_approach,
)
from src.api.main import create_app
from src.config import BASE_DIR, Settings
from training.export_ollama import render_modelfile
from training.prepare_dataset import build_training_dataset


class _StubLocalLLM(ExtractiveGroundedLLMProvider):
    """Simule un modèle Ollama local (edurag-local) hors-ligne pour vérifier le routage Dual-Mode."""

    name = "ollama:edurag-local"


class TestDualModeAndMLOps(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="test_dual_mode_")
        self.root = Path(self._tmpdir.name)
        self.settings = Settings(
            data_dir=self.root / "data",
            uploads_dir=self.root / "data" / "uploads",
            sqlite_path=self.root / "data" / "dual_test.db",
            chroma_dir=self.root / "data" / "chroma",
            embedding_provider="tfidf",
            llm_provider="extractive",
            vector_store_backend="local",
            gemini_api_key="",
            ollama_local_model="edurag-local",
            ollama_base_model="qwen2.5:1.5b",
        )
        self.app = create_app(settings=self.settings)
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_provider_resolution_for_gemini_and_local(self) -> None:
        # Gemini avec clé -> GeminiLLMProvider
        cfg_gem = Settings(
            data_dir=self.root / "d1",
            uploads_dir=self.root / "d1" / "u",
            sqlite_path=self.root / "d1" / "a.db",
            chroma_dir=self.root / "d1" / "c",
            gemini_api_key="dummy-key-for-test",
            gemini_model="gemini-2.0-flash",
        )
        p_gem = create_llm_provider_for_approach(cfg_gem, "gemini")
        self.assertIsInstance(p_gem, GeminiLLMProvider)
        self.assertEqual(p_gem.name, "gemini:gemini-2.0-flash")

        # Gemini sans clé -> fallback extractif propre
        p_gem_off = create_llm_provider_for_approach(self.settings, "gemini")
        self.assertIsInstance(p_gem_off, ExtractiveGroundedLLMProvider)

        # Local -> OllamaLLMProvider configuré sur edurag-local
        with patch(
            "src.ai.llm.check_ollama_availability",
            return_value={
                "reachable": True,
                "installed_models": ["edurag-local:latest", "qwen2.5:1.5b"],
                "matched_model": "edurag-local:latest",
            },
        ):
            p_loc = create_llm_provider_for_approach(self.settings, "local")
            self.assertIsInstance(p_loc, OllamaLLMProvider)
            self.assertEqual(p_loc.name, "ollama:edurag-local:latest")

    def test_approaches_endpoint_and_dual_mode_routing(self) -> None:
        with patch(
            "src.services.rag_service.check_ollama_availability",
            return_value={
                "reachable": True,
                "installed_models": ["edurag-local"],
                "matched_model": "edurag-local",
            },
        ):
            resp = self.client.get("/models/approaches")
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(body["default_approach"], "gemini")
            ids = {a["id"]: a for a in body["approaches"]}
            self.assertIn("gemini", ids)
            self.assertIn("local", ids)
            self.assertTrue(ids["local"]["available"])
            self.assertEqual(ids["local"]["model"], "edurag-local")

        # Charge les PDF de démo existants
        load_resp = self.client.post("/documents/load-samples")
        self.assertEqual(load_resp.status_code, 200)
        doc_ids = [d["id"] for d in load_resp.json()["loaded_documents"]]
        self.assertGreaterEqual(len(doc_ids), 1)

        # Injecte un stub pour l'approche "local" afin de vérifier le routage sans Ollama actif
        self.app.state.rag_service._approach_providers["local"] = _StubLocalLLM()

        q_local = self.client.post(
            "/questions",
            json={
                "question": "Quelles sont les quatre couches d'une application intelligente ?",
                "document_ids": doc_ids[:1],
                "llm_mode": "local",
            },
        )
        self.assertEqual(q_local.status_code, 200)
        self.assertEqual(q_local.json()["llm_provider"], "ollama:edurag-local")

        q_gemini = self.client.post(
            "/questions",
            json={
                "question": "Quelles sont les quatre couches d'une application intelligente ?",
                "document_ids": doc_ids[:1],
                "llm_mode": "gemini",
            },
        )
        self.assertEqual(q_gemini.status_code, 200)
        self.assertEqual(q_gemini.json()["llm_provider"], "extractive_grounded_offline")

        # Vérifie llm_mode sur /summaries, /quiz et /flashcards
        sum_resp = self.client.post(
            "/summaries",
            json={"document_id": doc_ids[0], "detail_level": "short", "llm_mode": "local"},
        )
        self.assertEqual(sum_resp.status_code, 200)
        self.assertEqual(sum_resp.json()["llm_provider"], "ollama:edurag-local")

        quiz_resp = self.client.post(
            "/quiz",
            json={"document_ids": doc_ids[:1], "num_questions": 3, "difficulty": "facile", "llm_mode": "local"},
        )
        self.assertEqual(quiz_resp.status_code, 200)
        self.assertEqual(quiz_resp.json()["llm_provider"], "ollama:edurag-local")

        fc_resp = self.client.post(
            "/flashcards",
            json={"document_ids": doc_ids[:1], "num_cards": 4, "llm_mode": "local"},
        )
        self.assertEqual(fc_resp.status_code, 200)
        self.assertEqual(fc_resp.json()["llm_provider"], "ollama:edurag-local")

    def test_dataset_builder_produces_grounded_and_refusal_splits(self) -> None:
        sample_dir = BASE_DIR / "data" / "sample_courses"
        out_dir = self.root / "training_out"
        stats = build_training_dataset(sample_dir=sample_dir, output_dir=out_dir, seed=42)

        self.assertGreater(stats["total_examples"], 10)
        self.assertGreater(stats["in_corpus_examples"], 5)
        self.assertGreater(stats["out_of_corpus_examples"], 3)
        self.assertTrue((out_dir / "train.jsonl").exists())
        self.assertTrue((out_dir / "val.jsonl").exists())
        self.assertTrue((out_dir / "test.jsonl").exists())
        self.assertTrue((out_dir / "dataset_stats.json").exists())

        train_rows = [
            json.loads(line)
            for line in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertTrue(any(r["in_corpus"] and "p." in r["output"] for r in train_rows))
        self.assertTrue(any(not r["in_corpus"] for r in train_rows))
        self.assertEqual(len(train_rows[0]["messages"]), 3)

    def test_manifest_modelfile_and_benchmark_metrics(self) -> None:
        manifest = json.loads(
            (BASE_DIR / "models" / "model_manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["manifest_version"], "2.0.0")
        self.assertIn("gemini", manifest["approaches"])
        self.assertIn("local", manifest["approaches"])
        self.assertEqual(manifest["approaches"]["local"]["base_model"], "Qwen/Qwen2.5-1.5B-Instruct")
        self.assertEqual(manifest["approaches"]["local"]["ollama_finetuned_tag"], "edurag-local")

        modelfile_txt = (BASE_DIR / "models" / "Modelfile").read_text(encoding="utf-8")
        self.assertIn("FROM qwen2.5:1.5b", modelfile_txt)
        self.assertIn("SYSTEM", modelfile_txt)

        rendered = render_modelfile(base_model="qwen2.5:1.5b", adapter_path=None)
        self.assertIn("FROM qwen2.5:1.5b", rendered)

        # Métriques de benchmark
        self.assertGreater(rouge_l_f1("architecture rag chromadb", "architecture rag avec chromadb"), 0.7)
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [1.0, 0.0]), 1.0, places=3)
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0, places=3)


if __name__ == "__main__":
    unittest.main()
