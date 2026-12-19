"""Fournisseurs d'embeddings modulaires (SentenceTransformers, OpenAI, Ollama, Fallback léger)."""

from __future__ import annotations

import logging
import re
import threading
import unicodedata
from abc import ABC, abstractmethod
from typing import Any, Sequence

import numpy as np
import requests
from sklearn.feature_extraction.text import HashingVectorizer

from src.config import Settings

logger = logging.getLogger(__name__)

FRENCH_STOPWORDS = {
    "les", "des", "une", "pour", "dans", "par", "sur", "avec", "est", "sont",
    "que", "qui", "quoi", "quel", "quelle", "quels", "quelles", "comment",
    "elle", "ils", "elles", "nous", "vous", "leur", "leurs", "plus", "moins",
    "tout", "tous", "toute", "toutes", "cette", "cet", "ces", "aux", "du",
    "de", "la", "le", "un", "et", "ou", "en", "au", "a", "d", "l", "se", "ce",
    "pas", "ne", "son", "sa", "ses", "etre", "avoir", "peut", "peuvent",
}


def normalize_for_lexical(text: str) -> str:
    """Normalise les accents et la ponctuation pour améliorer le rappel lexical FR/EN."""
    nfkd = unicodedata.normalize("NFKD", text.lower())
    without_accents = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    tokens = re.findall(r"[a-z0-9_+#]+", without_accents)
    filtered = [t for t in tokens if len(t) > 1 and t not in FRENCH_STOPWORDS]
    return " ".join(filtered) if filtered else without_accents


class EmbeddingProvider(ABC):
    """Interface abstraite pour la vectorisation de textes."""

    name: str = "base"

    @abstractmethod
    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode une liste de textes en vecteurs numériques normalisés."""

    def embed_query(self, query: str) -> list[float]:
        """Encode une requête unique."""
        return self.embed_texts([query])[0]


_ST_MODEL_CACHE: dict[str, Any] = {}
_ST_MODEL_LOCK = threading.Lock()


class SentenceTransformerEmbeddingProvider(EmbeddingProvider):
    """Embeddings denses multilingues locaux via sentence-transformers (mis en cache en mémoire)."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer

        self.name = f"sentence_transformers:{model_name}"
        with _ST_MODEL_LOCK:
            cached = _ST_MODEL_CACHE.get(model_name)
            if cached is None:
                cached = SentenceTransformer(model_name)
                _ST_MODEL_CACHE[model_name] = cached
            self._model = cached

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self._model.encode(
            list(texts),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [vec.tolist() for vec in vectors]


class OllamaEmbeddingProvider(EmbeddingProvider):
    """Embeddings locaux via serveur Ollama."""

    def __init__(self, base_url: str, model_name: str = "nomic-embed-text") -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.name = f"ollama:{model_name}"

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        results: list[list[float]] = []
        for text in texts:
            resp = requests.post(
                f"{self.base_url}/api/embeddings",
                json={"model": self.model_name, "prompt": text},
                timeout=30,
            )
            resp.raise_for_status()
            vec = np.array(resp.json()["embedding"], dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                vec = vec / norm
            results.append(vec.tolist())
        return results


class OpenAIEmbeddingProvider(EmbeddingProvider):
    """Embeddings via API compatible OpenAI."""

    def __init__(self, base_url: str, api_key: str, model_name: str = "text-embedding-3-small") -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model_name = model_name
        self.name = f"openai:{model_name}"

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        resp = requests.post(
            f"{self.base_url}/embeddings",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model_name, "input": list(texts)},
            timeout=30,
        )
        resp.raise_for_status()
        data = sorted(resp.json()["data"], key=lambda x: x["index"])
        return [item["embedding"] for item in data]


class HashingSemanticEmbeddingProvider(EmbeddingProvider):
    """Fallback déterministe léger combinant n-grammes de mots et de caractères (scikit-learn).

    Utilise alternate_sign=True pour préserver l'orthogonalité des textes hors-sujet
    et garantir une séparation nette entre questions dans-corpus et hors-corpus.
    """

    def __init__(self, n_features: int = 2048) -> None:
        self.name = f"hashing_hybrid_{n_features}d"
        self._word_vec = HashingVectorizer(
            n_features=n_features // 2,
            ngram_range=(1, 2),
            alternate_sign=True,
            norm="l2",
        )
        self._char_vec = HashingVectorizer(
            n_features=n_features // 2,
            analyzer="char_wb",
            ngram_range=(4, 5),
            alternate_sign=True,
            norm="l2",
        )

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        normalized = [normalize_for_lexical(t) for t in texts]
        w_mat = self._word_vec.transform(normalized).toarray() * 0.78
        c_mat = self._char_vec.transform(normalized).toarray() * 0.22
        combined = np.hstack([w_mat, c_mat]).astype(np.float32)
        norms = np.linalg.norm(combined, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        combined = combined / norms
        return combined.tolist()


def create_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Factory sélectionnant automatiquement le meilleur fournisseur d'embeddings disponible."""
    mode = settings.embedding_provider.lower()

    if mode == "tfidf":
        return HashingSemanticEmbeddingProvider()

    if mode == "ollama":
        return OllamaEmbeddingProvider(settings.ollama_base_url)

    if mode == "openai" and settings.llm_api_key:
        return OpenAIEmbeddingProvider(settings.llm_base_url, settings.llm_api_key)

    if mode in ("auto", "sentence_transformers"):
        try:
            return SentenceTransformerEmbeddingProvider(settings.embedding_model)
        except Exception as exc:
            if mode == "sentence_transformers":
                logger.warning("Échec du chargement SentenceTransformer (%s), bascule fallback.", exc)
            else:
                logger.info("SentenceTransformer indisponible (%s), utilisation du fallback Hashing.", exc)

    return HashingSemanticEmbeddingProvider()
