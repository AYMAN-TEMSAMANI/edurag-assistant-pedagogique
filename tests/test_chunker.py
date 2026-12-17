"""Tests unitaires du module de découpage (chunker) et de nettoyage PDF."""

from __future__ import annotations

import unittest

from src.ai.chunker import chunk_pages
from src.ai.pdf_parser import ExtractedPage, clean_extracted_text


class TestChunker(unittest.TestCase):
    def test_clean_extracted_text_removes_hyphens_and_extra_spaces(self) -> None:
        raw = "L'archi-\ntecture   RAG   est\n\n\n\nmodulaire."
        cleaned = clean_extracted_text(raw)
        self.assertEqual(cleaned, "L'architecture RAG est\n\nmodulaire.")

    def test_chunk_pages_produces_overlapping_chunks(self) -> None:
        long_text = " ".join(
            [f"Phrase numéro {i} décrivant l'architecture FastAPI et ChromaDB." for i in range(1, 25)]
        )
        pages = [ExtractedPage(page_number=1, text=long_text)]
        chunks = chunk_pages(
            pages,
            document_id="doc_test",
            document_title="Cours IA",
            course_name="IA",
            chunk_size=260,
            chunk_overlap=60,
        )
        self.assertGreater(len(chunks), 2)
        self.assertTrue(all(c.page_number == 1 for c in chunks))
        self.assertTrue(all(c.chunk_id.startswith("doc_test_c") for c in chunks))

    def test_chunk_pages_rejects_invalid_params(self) -> None:
        pages = [ExtractedPage(page_number=1, text="Contenu valide.")]
        with self.assertRaises(ValueError):
            chunk_pages(
                pages,
                document_id="d1",
                document_title="T",
                course_name="C",
                chunk_size=0,
            )
        with self.assertRaises(ValueError):
            chunk_pages(
                pages,
                document_id="d1",
                document_title="T",
                course_name="C",
                chunk_size=200,
                chunk_overlap=200,
            )

    def test_chunk_pages_handles_single_giant_sentence(self) -> None:
        giant = "A" * 1000
        pages = [ExtractedPage(page_number=2, text=giant)]
        chunks = chunk_pages(
            pages,
            document_id="d2",
            document_title="Giant",
            course_name="Test",
            chunk_size=300,
            chunk_overlap=50,
        )
        self.assertGreaterEqual(len(chunks), 4)
        self.assertTrue(all(len(c.text) <= 300 for c in chunks))


if __name__ == "__main__":
    unittest.main()
