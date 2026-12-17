"""Fournisseurs LLM modulaires (OpenAI/Groq, Gemini, Ollama local, Synthétiseur extractif)."""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from collections import Counter

import requests

from src.ai.embeddings import FRENCH_STOPWORDS, normalize_for_lexical
from src.ai.vector_store import RetrievedChunk
from src.config import Settings

logger = logging.getLogger(__name__)

RAG_SYSTEM_PROMPT = (
    "Tu es un assistant pédagogique universitaire rigoureux. "
    "Tu dois répondre UNIQUEMENT à partir des extraits de cours fournis dans le contexte. "
    "Cite explicitement les sources sous la forme [Titre du cours, p. X]. "
    "Si le contexte ne contient pas l'information demandée, dis-le clairement sans rien inventer. "
    "Réponds en français de manière claire, structurée et pédagogique."
)


class LLMProvider(ABC):
    """Interface commune pour la génération de réponses et de résumés."""

    name: str = "base"

    @abstractmethod
    def generate_rag_answer(self, question: str, contexts: list[RetrievedChunk]) -> str:
        """Génère une réponse pédagogique sourcée à partir des passages retrouvés."""

    @abstractmethod
    def generate_summary(
        self, document_title: str, full_text: str, detail_level: str = "medium"
    ) -> str:
        """Génère un résumé structuré d'un support de cours."""


class OpenAICompatibleLLMProvider(LLMProvider):
    """Compatible OpenAI, Groq, Mistral, OpenRouter et Together AI."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float = 0.15,
        timeout: int = 45,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self.name = f"openai_compatible:{model}"

    def _chat(self, system_prompt: str, user_prompt: str) -> str:
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "temperature": self.temperature,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()

    def generate_rag_answer(self, question: str, contexts: list[RetrievedChunk]) -> str:
        ctx_blocks = [
            f"[Source {i} | {c.document_title}, p. {c.page_number} | score={c.similarity_score:.2f}]\n{c.text}"
            for i, c in enumerate(contexts, start=1)
        ]
        prompt = (
            "Contexte issu des supports de cours :\n\n"
            + "\n\n---\n\n".join(ctx_blocks)
            + f"\n\nQuestion de l'étudiant : {question}\n\nRéponse sourcée :"
        )
        return self._chat(RAG_SYSTEM_PROMPT, prompt)

    def generate_summary(
        self, document_title: str, full_text: str, detail_level: str = "medium"
    ) -> str:
        instructions = {
            "short": "Rédige une synthèse concise en 5 points clés maximum.",
            "medium": "Rédige un résumé structuré avec objectifs, notions clés et points à retenir.",
            "detailed": "Rédige une fiche de révision complète et détaillée organisée par sections.",
        }
        truncated = full_text[:18000]
        prompt = (
            f"Support de cours : {document_title}\n"
            f"Consigne : {instructions.get(detail_level, instructions['medium'])}\n\n"
            f"Contenu du cours :\n{truncated}"
        )
        return self._chat(
            "Tu es un enseignant en école d'ingénieurs qui crée des fiches de révision claires en français.",
            prompt,
        )


class GeminiLLMProvider(LLMProvider):
    """Fournisseur Google Gemini via API REST officielle."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-2.0-flash",
        temperature: float = 0.15,
        timeout: int = 45,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self.name = f"gemini:{model}"

    def _generate(self, prompt: str) -> str:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )
        resp = requests.post(
            url,
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": self.temperature},
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        candidates = resp.json().get("candidates", [])
        if not candidates:
            raise RuntimeError("Réponse vide de l'API Gemini.")
        return candidates[0]["content"]["parts"][0]["text"].strip()

    def generate_rag_answer(self, question: str, contexts: list[RetrievedChunk]) -> str:
        ctx_blocks = [
            f"[{c.document_title}, p. {c.page_number}]\n{c.text}" for c in contexts
        ]
        prompt = (
            f"{RAG_SYSTEM_PROMPT}\n\nContexte :\n"
            + "\n\n".join(ctx_blocks)
            + f"\n\nQuestion : {question}\nRéponse :"
        )
        return self._generate(prompt)

    def generate_summary(
        self, document_title: str, full_text: str, detail_level: str = "medium"
    ) -> str:
        prompt = (
            f"Crée un résumé pédagogique ({detail_level}) en français du cours « {document_title} » :\n\n"
            f"{full_text[:18000]}"
        )
        return self._generate(prompt)


class OllamaLLMProvider(LLMProvider):
    """Fournisseur LLM 100 % local via Ollama."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        temperature: float = 0.15,
        timeout: int = 90,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self.name = f"ollama:{model}"

    def _chat(self, system_prompt: str, user_prompt: str) -> str:
        resp = requests.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "stream": False,
                "options": {"temperature": self.temperature},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"].strip()

    def generate_rag_answer(self, question: str, contexts: list[RetrievedChunk]) -> str:
        ctx_blocks = [
            f"[{c.document_title}, p. {c.page_number}]\n{c.text}" for c in contexts
        ]
        prompt = "Contexte :\n" + "\n\n".join(ctx_blocks) + f"\n\nQuestion : {question}"
        return self._chat(RAG_SYSTEM_PROMPT, prompt)

    def generate_summary(
        self, document_title: str, full_text: str, detail_level: str = "medium"
    ) -> str:
        prompt = (
            f"Résume le cours « {document_title} » (niveau : {detail_level}) en français structuré :\n\n"
            f"{full_text[:14000]}"
        )
        return self._chat(
            "Tu es un enseignant universitaire rédigeant des synthèses pédagogiques.",
            prompt,
        )


class ExtractiveGroundedLLMProvider(LLMProvider):
    """Synthétiseur extractif 100 % fidèle aux sources (fonctionne hors-ligne sans clé API).

    Sélectionne les phrases les plus pertinentes dans les passages retrouvés et cite
    systématiquement leur document et numéro de page, garantissant zéro hallucination.
    """

    name: str = "extractive_grounded_offline"

    def generate_rag_answer(self, question: str, contexts: list[RetrievedChunk]) -> str:
        q_tokens = set(normalize_for_lexical(question).split())
        scored_sentences: list[tuple[float, str, RetrievedChunk]] = []

        for chunk in contexts:
            sentences = [
                s.strip()
                for s in re.split(r"(?<=[.!?])\s+", chunk.text)
                if len(s.strip()) >= 25
            ]
            if not sentences:
                sentences = [chunk.text.strip()]
            for sentence in sentences:
                s_tokens = set(normalize_for_lexical(sentence).split())
                overlap = len(q_tokens & s_tokens) / max(1, len(q_tokens))
                score = 0.65 * chunk.similarity_score + 0.35 * overlap
                scored_sentences.append((score, sentence, chunk))

        scored_sentences.sort(key=lambda item: item[0], reverse=True)

        selected: list[tuple[str, RetrievedChunk]] = []
        seen_norm: set[str] = set()
        for _, sent, chunk in scored_sentences:
            key = sent.lower()[:80]
            if key in seen_norm:
                continue
            seen_norm.add(key)
            selected.append((sent, chunk))
            if len(selected) >= 4:
                break

        if not selected:
            return (
                "Les supports de cours disponibles ne contiennent pas d'élément suffisant "
                "pour répondre précisément à cette question."
            )

        lead_sent, lead_chunk = selected[0]
        lines = [
            f"D'après les supports de cours, {lead_sent[0].lower() + lead_sent[1:] if len(lead_sent) > 1 else lead_sent} "
            f"[{lead_chunk.document_title}, p. {lead_chunk.page_number}].",
        ]
        if len(selected) > 1:
            lines.append("\nPoints complémentaires issus des cours :")
            for sent, chunk in selected[1:]:
                lines.append(f"- {sent} [{chunk.document_title}, p. {chunk.page_number}]")
        return "\n".join(lines)

    def generate_summary(
        self, document_title: str, full_text: str, detail_level: str = "medium"
    ) -> str:
        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", full_text))
            if len(s.strip()) >= 35
        ]
        if not sentences:
            return f"Le document « {document_title} » contient trop peu de texte pour être résumé."

        # Score chaque phrase par fréquence des termes significatifs du document
        all_tokens = [
            tok
            for tok in normalize_for_lexical(full_text).split()
            if len(tok) > 3 and tok not in FRENCH_STOPWORDS
        ]
        freq = Counter(all_tokens)
        max_freq = max(freq.values(), default=1)

        ranked: list[tuple[float, int, str]] = []
        for idx, sent in enumerate(sentences):
            tokens = normalize_for_lexical(sent).split()
            if not tokens:
                continue
            score = sum(freq.get(t, 0) / max_freq for t in set(tokens)) / (len(tokens) ** 0.5)
            # Bonus léger pour les phrases d'introduction de section
            if idx < 3:
                score *= 1.15
            ranked.append((score, idx, sent))

        target_count = {"short": 4, "medium": 7, "detailed": 11}.get(detail_level, 7)
        top_sentences = sorted(
            sorted(ranked, key=lambda x: x[0], reverse=True)[:target_count],
            key=lambda x: x[1],
        )

        bullet_lines = [f"- {sent}" for _, _, sent in top_sentences]
        return (
            f"### Synthèse du support : {document_title}\n\n"
            + "\n".join(bullet_lines)
        )


def create_llm_provider(settings: Settings) -> LLMProvider:
    """Factory choisissant le fournisseur LLM actif selon la configuration."""
    mode = settings.llm_provider.lower()

    if mode == "extractive":
        return ExtractiveGroundedLLMProvider()

    if mode == "openai" or (mode == "auto" and settings.llm_api_key):
        if settings.llm_api_key:
            return OpenAICompatibleLLMProvider(
                base_url=settings.llm_base_url,
                api_key=settings.llm_api_key,
                model=settings.llm_model,
                temperature=settings.llm_temperature,
                timeout=settings.llm_timeout_seconds,
            )

    if mode == "gemini" or (mode == "auto" and settings.gemini_api_key):
        if settings.gemini_api_key:
            return GeminiLLMProvider(
                api_key=settings.gemini_api_key,
                model=settings.gemini_model,
                temperature=settings.llm_temperature,
                timeout=settings.llm_timeout_seconds,
            )

    if mode == "ollama":
        return OllamaLLMProvider(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            temperature=settings.llm_temperature,
            timeout=settings.llm_timeout_seconds,
        )

    logger.info(
        "Aucune clé API LLM configurée : activation du synthétiseur extractif sourcé hors-ligne."
    )
    return ExtractiveGroundedLLMProvider()
