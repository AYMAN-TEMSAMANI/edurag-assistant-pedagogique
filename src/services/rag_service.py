"""Couche logique métier : orchestration RAG, gestion documentaire, résumés, recommandations et historique."""

from __future__ import annotations

import hashlib
import logging
import re
import time
import uuid
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional
import unicodedata

import numpy as np

from src.ai.chunker import chunk_pages
from src.ai.embeddings import (
    FRENCH_STOPWORDS,
    EmbeddingProvider,
    create_embedding_provider,
    normalize_for_lexical,
)
from src.ai.llm import (
    ExtractiveGroundedLLMProvider,
    LLMProvider,
    check_ollama_availability,
    create_llm_provider,
    create_llm_provider_for_approach,
)
from src.ai.pdf_parser import PDFExtractionError, extract_pdf_pages
from src.ai.vector_store import RetrievedChunk, VectorStore, create_vector_store
from src.config import BASE_DIR, Settings
from src.data.database import SQLiteRepository

logger = logging.getLogger(__name__)

_CASUAL_GREETINGS = {
    "bonjour", "bonsoir", "salut", "coucou", "hello", "hi", "hey", "yo",
    "salam", "slm", "salem", "salam alaykum", "salam aleykoum", "marhaba",
    "hola", "good morning", "good evening", "good afternoon", "hey there",
    "hi there", "hello there", "bonjour edurag", "salut edurag", "hello edurag",
    "hi edurag", "hey edurag", "salam khoya", "salam bro", "salut frero", "wesh",
}

_HOW_ARE_YOU_PHRASES = {
    "ca va", "comment ca va", "comment vas tu", "comment allez vous",
    "tu vas bien", "vous allez bien", "quoi de neuf", "ca roule",
    "how are you", "how are u", "how r u", "how are you doing",
    "how is it going", "hows it going", "whats up", "what is up", "sup",
    "bonjour ca va", "salut ca va", "hello how are you", "hi how are you",
    "hey how are you", "hi how are u", "labas", "labas alik", "kidayr",
    "kidayra", "bikhir", "salam labas", "slm labas", "cv", "ca va bien",
}

_THANKS_PHRASES = {
    "merci", "merci beaucoup", "merci bcp", "merci bien", "merci infiniment", "mille mercis",
    "thanks", "thank you", "thank you very much", "thanks a lot", "thx", "ty",
    "tysm", "awesome", "great", "cool", "perfect", "parfait", "super", "genial",
    "top", "nikel", "nickel", "d accord", "ok merci", "okay thanks", "cool thanks",
    "parfait merci", "super merci", "merci edurag", "thanks edurag",
    "chokran", "shokran", "baraka lahou fik", "lah yhfdk", "merci frero", "merci bro",
}

_WHO_ARE_YOU_PHRASES = {
    "who are you", "what are you", "tell me about yourself", "introduce yourself",
    "what is edurag", "whats edurag", "who is edurag",
    "qui es tu", "tu es qui", "t es qui", "tes qui", "vous etes qui", "qui etes vous",
    "c est quoi edurag", "presente toi", "presentez vous", "chkon nta", "shkon nta",
}

_HELP_PHRASES = {
    "help", "help me", "what can you do", "how do you work", "how does this work",
    "how to use this", "what can i ask", "aide", "aide moi", "aidez moi",
    "que peux tu faire", "tu peux faire quoi", "comment tu fonctionnes",
    "comment ca marche", "comment t utiliser", "besoin d aide",
}

_GOODBYE_PHRASES = {
    "bye", "goodbye", "good bye", "see you", "see ya", "later", "take care",
    "au revoir", "a bientot", "a plus", "a tout a l heure", "bonne journee",
    "bonne soiree", "bonne nuit", "ciao", "salut bye",
}


def _normalize_plain(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text.lower())
    plain = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    plain = re.sub(r"[^a-z0-9\s]", " ", plain)
    return re.sub(r"\s+", " ", plain).strip()


def _looks_english(text: str) -> bool:
    plain = _normalize_plain(text)
    en_markers = {
        "what", "whats", "which", "who", "how", "why", "where", "when",
        "list", "show", "files", "courses", "documents", "sources",
        "about", "abt", "summary", "summarize", "overview", "outline",
        "hello", "hi", "hey", "thanks", "thank", "thx", "bye", "goodbye",
        "help", "explain", "simpler", "simple", "example", "elaborate",
        "clarify", "tell", "give", "more", "details", "are", "you", "your",
        "this", "that", "the", "can", "could", "please", "does", "or",
        "analogy", "rephrase", "translate", "compare", "recipe",
    }
    fr_markers = {
        "quels", "quelles", "quel", "quelle", "qui", "comment", "pourquoi",
        "cours", "fichiers", "parle", "quoi", "resume", "resumer", "rapport",
        "bonjour", "bonsoir", "salut", "coucou", "merci", "bibliotheque",
        "explique", "expliquer", "simplement", "simplifie", "exemple",
        "developpe", "approfondis", "details", "aide", "peux", "donne",
        "avec", "dans", "pour", "les", "des", "une", "est", "sont",
        "recette", "analogie", "reformule", "revoir", "bientot", "ca", "va",
    }
    words = set(plain.split())
    en_hits = len(words & en_markers)
    fr_hits = len(words & fr_markers)
    if en_hits != fr_hits:
        return en_hits > fr_hits
    return any(tok in words for tok in ("hello", "hi", "hey", "thanks", "thank", "bye", "abt", "whats", "eli5"))


def _detect_daily_chat(text: str) -> Optional[str]:
    """Détecte les salutations et messages conversationnels du quotidien sans requête documentaire."""
    plain = _normalize_plain(text)
    if not plain or len(plain.split()) > 7:
        return None
    if plain in _HOW_ARE_YOU_PHRASES:
        return "how_are_you"
    if plain in _THANKS_PHRASES:
        return "thanks"
    if plain in _WHO_ARE_YOU_PHRASES:
        return "who_are_you"
    if plain in _HELP_PHRASES:
        return "help"
    if plain in _GOODBYE_PHRASES:
        return "goodbye"
    if plain in _CASUAL_GREETINGS:
        return "greeting"

    words = plain.split()
    if len(words) <= 4 and words[0] in {
        "bonjour", "bonsoir", "salut", "coucou", "hello", "hi", "hey", "salam", "slm", "merci", "thanks", "yo"
    } and all(
        w in {
            "bonjour", "bonsoir", "salut", "coucou", "hello", "hi", "hey", "salam", "slm", "yo",
            "edurag", "assistant", "there", "tout", "le", "monde", "a", "tous", "bro", "mate",
            "merci", "beaucoup", "thanks", "thank", "you", "ca", "va", "bien", "alaykum",
            "aleykoum", "how", "are", "u", "doing",
        }
        for w in words
    ):
        if any(w in {"merci", "thanks", "thank"} for w in words):
            return "thanks"
        if any(w in {"va", "how", "doing"} for w in words):
            return "how_are_you"
        return "greeting"
    return None


def _build_daily_chat_reply(intent: str, is_en: bool, doc_count: int) -> str:
    """Construit une réponse chaleureuse et naturelle dans la langue de l'utilisateur."""
    if is_en:
        doc_note = (
            f"You currently have **{doc_count} PDF course document{'s' if doc_count > 1 else ''}** ready to explore."
            if doc_count > 0
            else "Upload a PDF or click **Load Demo Courses** to get started."
        )
        replies = {
            "greeting": (
                f"Hello! I'm **EduRAG**, your pedagogical tutor grounded in your course PDFs. {doc_note}\n\n"
                "Ask me anything about your chapters, request a structured summary, or try a follow-up like *\"explain that simpler\"*!"
            ),
            "how_are_you": (
                f"I'm doing great, thanks for asking! Ready to help you study whenever you are. {doc_note}\n\n"
                "What concept or PDF chapter would you like to dive into today?"
            ),
            "thanks": (
                "You're very welcome! Let me know if you'd like an example, a simpler explanation, or exam practice questions on your courses."
            ),
            "who_are_you": (
                "I'm **EduRAG**, an AI teaching assistant built with **Retrieval-Augmented Generation (RAG)**. "
                "Every answer I give is strictly grounded in your uploaded PDF courses with page-by-page citations and anti-hallucination verification.\n\n"
                f"{doc_note}"
            ),
            "help": (
                "Here is how I can help you study:\n"
                "- **Grounded Q&A**: Ask specific questions about your PDFs and click any `[1]` badge to inspect the exact page.\n"
                "- **Follow-ups**: Say *\"explain that simpler\"*, *\"give me an example\"*, or *\"elaborate\"* to dig deeper.\n"
                "- **Smart Overviews**: Ask *\"what's this PDF about?\"* for a structured summary.\n"
                "- **Studio Tools**: Generate study sheets, practice quizzes, or revision recommendations on the right panel."
            ),
            "goodbye": (
                "See you soon! Good luck with your studies — feel free to come back anytime you want to review your courses."
            ),
        }
        return replies.get(intent, replies["greeting"])

    doc_note = (
        f"Vous avez actuellement **{doc_count} support{'s' if doc_count > 1 else ''} de cours PDF** prêt{'s' if doc_count > 1 else ''} à être interrogé{'s' if doc_count > 1 else ''}."
        if doc_count > 0
        else "Importez un PDF ou cliquez sur **Charger les 3 cours de démo** pour démarrer."
    )
    replies = {
        "greeting": (
            f"Bonjour ! Je suis **EduRAG**, votre tuteur pédagogique ancré dans vos supports de cours PDF. {doc_note}\n\n"
            "Posez-moi une question sur un chapitre, demandez un résumé structuré ou explorez les outils du panneau **Studio**."
        ),
        "how_are_you": (
            f"Je vais très bien, merci de demander ! Je suis prêt à vous accompagner dans vos révisions. {doc_note}\n\n"
            "Quelle notion ou quel chapitre souhaitez-vous explorer aujourd'hui ?"
        ),
        "thanks": (
            "Avec plaisir ! N'hésitez pas si vous souhaitez un exemple concret, une explication plus simple ou des questions d'entraînement sur vos cours."
        ),
        "who_are_you": (
            "Je suis **EduRAG**, un assistant pédagogique intelligent basé sur l'architecture **RAG (Retrieval-Augmented Generation)**. "
            "Je réponds exclusivement à partir de vos supports de cours PDF avec des citations page par page et un garde-fou anti-hallucination.\n\n"
            f"{doc_note}"
        ),
        "help": (
            "Voici comment je peux vous aider dans vos révisions :\n"
            "- **Questions sourcées** : Posez vos questions sur les PDF et cliquez sur les badges `[1]` pour inspecter la page exacte.\n"
            "- **Suivi pédagogique** : Demandez *« explique plus simplement »*, *« donne un exemple »* ou *« développe »* après une réponse.\n"
            "- **Synthèses rapides** : Demandez *« de quoi parle ce PDF ? »* ou *« résume le cours »*.\n"
            "- **Outils Studio** : Générez des fiches de révision, des quiz QCM ou des recommandations de pages à droite."
        ),
        "goodbye": (
            "À très bientôt et bonnes révisions ! Revenez quand vous voulez pour préparer vos examens."
        ),
    }
    return replies.get(intent, replies["greeting"])


_DOC_LIST_PATTERNS = (
    r"\bwhat\s+(?:courses?|documents?|docs?|pdfs?|files?|sources?)\b",
    r"\bwhich\s+(?:courses?|documents?|docs?|pdfs?|files?|sources?)\b",
    r"\blist\s+(?:all\s+|the\s+|my\s+)?(?:courses?|documents?|docs?|pdfs?|files?|sources?)\b",
    r"\bshow\s+(?:me\s+)?(?:all\s+|the\s+|my\s+)?(?:courses?|documents?|docs?|pdfs?|files?|sources?)\b",
    r"\b(?:quels?|quelles?)\s+(?:sont\s+(?:les\s+|mes\s+)?)?(?:cours|documents?|pdfs?|fichiers?|sources?|supports?)\b",
    r"\bliste\s+(?:des\s+|de\s+mes\s+)?(?:cours|documents?|pdfs?|fichiers?|sources?|supports?)\b",
    r"\b(?:tu\s+as|avez\s+vous|as\s+tu)\s+(?:quoi|quels?)\s+(?:comme\s+)?(?:cours|documents?|pdfs?|fichiers?|sources?)\b",
    r"\b(?:dans|contient)\s+(?:la\s+|ma\s+)?bibliotheque\b",
)


def _is_document_list_question(text: str) -> bool:
    """Détecte les méta-questions demandant la liste des cours/PDF disponibles."""
    plain = _normalize_plain(text)
    return any(re.search(pat, plain) for pat in _DOC_LIST_PATTERNS)


_OVERVIEW_PATTERNS = (
    r"\b(?:ca\s+)?parle\s+de\s+quoi\b",
    r"\bde\s+quoi\s+(?:ca\s+)?(?:parle|traite|s\s+agit)\b",
    r"\btraite\s+de\s+quoi\b",
    r"\bc\s*est\s+quoi\s+(?:le|ce|la|l)\s+(?:rapport|document|cours|pdf|fichier|support|stage)\b",
    r"\b(?:resume|resumer|resumes|synthese|synthetise|presente|presenter|grandes\s+lignes|points\s+cles)\b",
    r"\b(?:summary|summarize|overview|outline|tldr|tl\s+dr|key\s+takeaways|main\s+points)\b",
    r"\bwhat\s*(?:is|s)\s+(?:this|the|it)\s*(?:report|document|doc|course|pdf|file)?\s*(?:about|abt)\b",
    r"\bwhats?\s+(?:the|this)\s+(?:pdf|doc|document|course|file|report)\b",
    r"\bwhat\s+does\s+(?:this|the|it)\s*(?:report|document|doc|course|pdf|file)?\s*(?:talk|cover|say|contain)\b",
    r"\btell\s+me\s+(?:about|abt)\s+(?:the|this)\s+(?:report|document|doc|course|pdf|file)\b",
    r"\b(?:pdf|doc|document|course|file)\s+(?:about|abt)\b",
)


def _is_overview_question(text: str) -> bool:
    """Détecte les questions globales demandant le sujet ou la synthèse d'un document."""
    plain = _normalize_plain(text)
    if any(re.search(pat, plain) for pat in _OVERVIEW_PATTERNS):
        return True
    words = plain.split()
    if len(words) <= 6 and "abt" in words and any(
        w in words for w in ("what", "whats", "this", "pdf", "doc", "course", "file", "it")
    ):
        return True
    return False


_FOLLOWUP_PATTERNS = (
    r"\b(?:explain|make)\s+(?:that|it|this)?\s*(?:simpler|more\s+simply|easier|like\s+i\s*(?:am|m)\s*5)\b",
    r"\b(?:simpler|eli5|in\s+simple\s+terms|dumb\s+it\s+down|more\s+simply|i\s+dont\s+understand|didn\s*t\s+understand)\b",
    r"\b(?:give|show)\s+(?:me\s+)?(?:an?\s+|some\s+)?(?:concrete\s+|simple\s+|real\s+world\s+)?(?:example|examples|analogy|analogies)\b",
    r"\b(?:for\s+example|an\s+example|an\s+analogy)\b",
    r"\b(?:elaborate|tell\s+me\s+more|go\s+deeper|more\s+details?|expand\s+on|explain\s+more|clarify|rephrase|continue|keep\s+going)\b",
    r"\b(?:why|how\s+so|what\s+do\s+you\s+mean|summarize\s+that|translate\s+that)\b",
    r"\b(?:j\s*ai\s+rien\s+compris|rien\s+compris|je\s+(?:ne\s+)?comprends?\s+pas|c\s*est\s+trop\s+complique|pas\s+compris|ma\s+fhemtch)\b",
    r"\b(?:comme\s+si\s+j\s*avais\s+5\s+ans|comme\s+a\s+un\s+enfant|refais\s+plus\s+simple)\b",
    r"\b(?:explique|expliquer|rendre)\s+(?:ca|cela|le|la)?\s*(?:plus\s+simplement|plus\s+simple|en\s+plus\s+simple|comme\s+si)\b",
    r"\b(?:plus\s+simple|plus\s+simplement|simplifie|vulgarise)\b",
    r"\b(?:donne|donner|donne\s+moi|propose)\s+(?:un|des|une)\s+(?:exemple|exemples|analogie)\b",
    r"\b(?:un\s+exemple|par\s+exemple|exemple\s+concret|avec\s+une\s+analogie|une\s+analogie)\b",
    r"\b(?:developpe|developper|approfondis|approfondir|plus\s+de\s+details?|dis\s+m\s+en\s+plus|en\s+savoir\s+plus|precise|preciser|reformule|reformuler|resume\s+ca|traduis\s+ca)\b",
    r"\b(?:pourquoi|comment\s+ca|c\s+est\s+a\s+dire)\b",
    r"^(?:et\s+(?:pour|sinon|comment|qu\s+en\s+est\s+il)|and\s+(?:what\s+about|how\s+about))\b",
    r"^(?:en\s+francais|en\s+anglais|in\s+french|in\s+english)\b",
)


def _is_followup_question(text: str) -> bool:
    """Détecte une question de suivi pédagogique qui s'appuie sur l'échange précédent."""
    plain = _normalize_plain(text)
    if not plain:
        return False
    if any(re.search(pat, plain) for pat in _FOLLOWUP_PATTERNS):
        return True
    words = plain.split()
    if len(words) <= 6 and any(
        w in {"ca", "cela", "that", "this", "it", "them"} for w in words
    ) and any(
        w in {
            "explique", "explain", "detail", "details", "exemple", "example",
            "pourquoi", "why", "comment", "how", "simple", "simpler", "clarify",
            "more", "plus", "mean", "veut", "dire", "compare", "comparer",
        }
        for w in words
    ):
        return True
    return False


_TITLE_MATCH_STOPWORDS = FRENCH_STOPWORDS | {
    "what", "which", "this", "that", "about", "does", "have", "from", "with", "into",
    "your", "they", "them", "there", "where", "when", "tell", "explain", "summary",
    "summarize", "overview", "parle", "parler", "quoi", "traite", "resume", "resumer",
    "explique", "presente", "cours", "document", "documents", "fichier", "fichiers",
    "source", "sources", "support", "supports", "pdf", "pdfs", "page", "pages",
    "the", "and", "for", "are", "how", "why", "who", "est", "les", "des", "une", "que",
}

_ACADEMIC_ACRONYMS: tuple[tuple[str, str], ...] = (
    (r"\breg\s+log\b", "régression logistique"),
    (r"\breglog\b", "régression logistique"),
    (r"\blogreg\b", "régression logistique"),
    (r"\breg\s+lin\b", "régression linéaire"),
    (r"\breglin\b", "régression linéaire"),
    (r"\blinreg\b", "régression linéaire"),
    (r"\bcv\b", "validation croisée cross-validation"),
    (r"\bml\b", "machine learning apprentissage automatique"),
    (r"\bdl\b", "deep learning apprentissage profond"),
    (r"\bia\b", "intelligence artificielle"),
    (r"\bai\b", "intelligence artificielle artificial intelligence"),
    (r"\bbdd?\b", "base de données"),
    (r"\bsgbd\b", "système de gestion de base de données"),
    (r"\bnlp\b", "traitement automatique du langage naturel"),
    (r"\btal\b", "traitement automatique du langage naturel"),
    (r"\bsvm\b", "machine à vecteurs de support SVM"),
    (r"\bknn\b", "k plus proches voisins KNN"),
    (r"\bacp\b", "analyse en composantes principales ACP"),
    (r"\bpca\b", "analyse en composantes principales PCA"),
    (r"\broc\b", "courbe ROC AUC classification"),
    (r"\bauc\b", "AUC ROC classification"),
    (r"\brmse\b", "erreur quadratique moyenne RMSE"),
    (r"\bmae\b", "erreur absolue moyenne MAE"),
    (r"\brag\b", "RAG Retrieval-Augmented Generation"),
    (r"\bllm\b", "LLM grand modèle de langage"),
    (r"\bcnn\b", "réseau de neurones convolutifs CNN"),
    (r"\brnn\b", "réseau de neurones récurrents RNN"),
)


def _expand_academic_query(query: str) -> tuple[str, list[str]]:
    """Développe les abréviations académiques FR/ML courantes pour améliorer le rappel."""
    plain = _normalize_plain(query)
    expansions: list[str] = []
    for pattern, expanded in _ACADEMIC_ACRONYMS:
        if re.search(pattern, plain, re.IGNORECASE):
            exp_plain = _normalize_plain(expanded)
            if exp_plain not in plain and expanded not in expansions:
                expansions.append(expanded)
    if not expansions:
        return query, []
    return f"{query} ({' ; '.join(expansions)})", expansions


def _is_stub_slide(text: str) -> bool:
    """Détecte une diapositive intercalaire / titre vide (< 45 caractères utiles)."""
    stripped = re.sub(r"\s+", " ", text or "").strip()
    return len(stripped) < 45


def _match_documents_by_title(query: str, docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Retourne les documents dont le titre ou nom de fichier correspond à un mot-clé de la question."""
    q_tokens = [
        t for t in _normalize_plain(query).split()
        if len(t) >= 3 and t not in _TITLE_MATCH_STOPWORDS
    ]
    if not q_tokens:
        return []

    scored: list[tuple[int, dict[str, Any]]] = []
    for doc in docs:
        haystack = set(
            _normalize_plain(f"{doc.get('title', '')} {doc.get('filename', '')}").split()
        )
        hits = sum(
            1
            for qt in q_tokens
            if qt in haystack
            or any(
                (ht.startswith(qt) or qt.startswith(ht))
                for ht in haystack
                if len(ht) >= 3 and min(len(ht), len(qt)) >= 3
            )
        )
        if hits > 0:
            scored.append((hits, doc))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    if not scored:
        return []
    top_hits = scored[0][0]
    return [doc for hits, doc in scored if hits == top_hits]


_RESIDUAL_TOC_RE = re.compile(r"(?:\.{4,}|(?:\.\s+){3,}|table\s+des\s+mati[eè]res|sommaire\s*$)", re.IGNORECASE)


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
        self._approach_providers: dict[str, LLMProvider] = {}
        self._embed_query_lru = lru_cache(maxsize=128)(self._embed_query_raw)

    def _resolve_llm(self, llm_mode: Optional[str] = None) -> LLMProvider:
        """Retourne le fournisseur LLM correspondant à l'approche demandée ('gemini' | 'local')."""
        if not llm_mode:
            return self.llm
        mode = llm_mode.strip().lower()
        if mode not in ("gemini", "local"):
            return self.llm
        if mode not in self._approach_providers:
            self._approach_providers[mode] = create_llm_provider_for_approach(
                self.settings, mode, default_provider=self.llm
            )
        return self._approach_providers[mode]

    def get_approaches_status(self) -> dict[str, Any]:
        """Retourne l'état de disponibilité des deux approches (Cloud Gemini vs Local Fine-tuné)."""
        gemini_ready = bool(self.settings.gemini_api_key)
        ollama_info = check_ollama_availability(
            self.settings.ollama_base_url,
            preferred_models=[self.settings.ollama_local_model, self.settings.ollama_base_model],
            timeout=1.2,
        )
        adapter_ready = (self.settings.lora_adapter_dir / "adapter_config.json").exists()
        local_model = ollama_info.get("matched_model") or self.settings.ollama_local_model
        local_ready = bool(ollama_info.get("reachable") and ollama_info.get("matched_model"))

        if ollama_info.get("reachable") and not ollama_info.get("matched_model"):
            local_details = (
                f"Serveur Ollama actif ({self.settings.ollama_base_url}), mais le modèle "
                f"'{self.settings.ollama_local_model}' / '{self.settings.ollama_base_model}' "
                "n'est pas encore installé (lancez `python training/export_ollama.py`)."
            )
        elif local_ready:
            local_details = (
                f"Ollama prêt sur {self.settings.ollama_base_url} avec le modèle `{local_model}`"
                + (" (adaptateur LoRA détecté)." if adapter_ready else ".")
            )
        else:
            local_details = (
                f"Serveur Ollama non détecté sur {self.settings.ollama_base_url} "
                "(bascule extractive hors-ligne automatique si sélectionné)."
            )

        default_app = "local" if self.settings.default_approach.lower() == "local" else "gemini"
        return {
            "default_approach": default_app,
            "active_llm_provider": self.llm.name,
            "approaches": [
                {
                    "id": "gemini",
                    "label": "Cloud · Gemini API",
                    "provider": "gemini",
                    "model": self.settings.gemini_model,
                    "available": gemini_ready,
                    "is_default": default_app == "gemini",
                    "details": (
                        f"API Gemini configurée ({self.settings.gemini_model}) — Vision OCR, Nano Banana & Studio complet."
                        if gemini_ready
                        else "Clé GEMINI_API_KEY non configurée (bascule extractive hors-ligne active)."
                    ),
                    "model_size_gb": 0.0,
                    "finetuned_adapter_ready": False,
                },
                {
                    "id": "local",
                    "label": "Local Fine-tuné · Qwen2.5-1.5B (Ollama)",
                    "provider": "ollama",
                    "model": local_model,
                    "available": local_ready,
                    "is_default": default_app == "local",
                    "details": local_details,
                    "model_size_gb": 0.98,
                    "finetuned_adapter_ready": adapter_ready,
                },
            ],
        }

    def _embed_query_raw(self, normalized_key: str) -> tuple[float, ...]:
        return tuple(self.embeddings.embed_query(normalized_key))

    def _embed_query_cached(self, query: str) -> list[float]:
        key = re.sub(r"\s+", " ", query.strip().lower())
        return list(self._embed_query_lru(key))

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
            vision_enabled = self.settings.embedding_provider.lower() != "tfidf"
            pages = extract_pdf_pages(
                stored_path,
                enable_vision_ocr=vision_enabled,
                gemini_api_key=self.settings.gemini_api_key,
                gemini_model=self.settings.gemini_model,
            )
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
        except Exception:
            try:
                self.vector_store.delete_document(doc_id)
            except Exception:
                pass
            if stored_path.exists():
                stored_path.unlink(missing_ok=True)
            raise

    def load_sample_courses(
        self,
        sample_dir: Optional[Path] = None,
        course_name: str = "Développement d'Applications IA",
    ) -> dict[str, Any]:
        """Indexe tous les PDF présents dans data/sample_courses/ en ignorant proprement les doublons."""
        target_dir = Path(sample_dir) if sample_dir is not None else (BASE_DIR / "data" / "sample_courses")
        pdf_files = sorted(target_dir.glob("*.pdf")) if target_dir.exists() else []

        if not pdf_files:
            try:
                from scripts.generate_sample_courses import build_sample_pdfs

                pdf_files = sorted(build_sample_pdfs(target_dir))
            except Exception as exc:
                raise FileNotFoundError(
                    f"Aucun cours de démonstration trouvé dans {target_dir} ({exc})."
                ) from exc

        loaded_documents: list[dict[str, Any]] = []
        skipped_filenames: list[str] = []

        for pdf_path in pdf_files:
            content = pdf_path.read_bytes()
            try:
                doc = self.ingest_pdf_bytes(
                    filename=pdf_path.name,
                    content=content,
                    course_name=course_name,
                )
                loaded_documents.append(doc)
            except DuplicateDocumentError:
                skipped_filenames.append(pdf_path.name)

        loaded_count = len(loaded_documents)
        skipped_count = len(skipped_filenames)

        if loaded_count > 0 and skipped_count > 0:
            message = (
                f"{loaded_count} cours de démo indexé(s) avec succès "
                f"({skipped_count} déjà présent(s) ignoré(s))."
            )
        elif loaded_count > 0:
            message = f"{loaded_count} cours de démo indexé(s) avec succès."
        else:
            message = f"Les {skipped_count} cours de démo sont déjà indexés dans votre bibliothèque."

        return {
            "message": message,
            "loaded_count": loaded_count,
            "skipped_count": skipped_count,
            "loaded_documents": loaded_documents,
            "skipped_filenames": skipped_filenames,
        }

    def list_documents(self) -> list[dict[str, Any]]:
        return self.repo.list_documents()

    def get_document_detail(self, document_id: str) -> dict[str, Any]:
        doc = self.repo.get_document(document_id)
        if not doc:
            raise DocumentNotFoundError(f"Document introuvable : {document_id}")
        chunks = self.vector_store.get_document_chunks(document_id)
        return {"document": doc, "preview_chunks": chunks}

    def reindex_document(self, document_id: str) -> dict[str, Any]:
        """Ré-extrait (avec Vision OCR) et ré-indexe un PDF déjà importé sans suppression manuelle."""
        doc = self.repo.get_document(document_id)
        if not doc:
            raise DocumentNotFoundError(f"Document introuvable : {document_id}")

        stored_path = Path(doc["file_path"])
        if not stored_path.exists():
            raise FileNotFoundError(
                f"Le fichier source PDF n'existe plus sur le disque : {stored_path.name}"
            )

        vision_enabled = self.settings.embedding_provider.lower() != "tfidf"
        pages = extract_pdf_pages(
            stored_path,
            enable_vision_ocr=vision_enabled,
            gemini_api_key=self.settings.gemini_api_key,
            gemini_model=self.settings.gemini_model,
        )
        chunks = chunk_pages(
            pages,
            document_id=doc["id"],
            document_title=doc["title"],
            course_name=doc["course_name"],
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        if not chunks:
            raise PDFExtractionError("Aucun segment exploitable n'a pu être généré lors de la ré-indexation.")

        vectors = self.embeddings.embed_texts([c.text for c in chunks])
        self.vector_store.delete_document(doc["id"])
        self.vector_store.add_chunks(chunks, vectors)
        updated_doc = self.repo.update_document_stats(
            doc["id"], page_count=len(pages), chunk_count=len(chunks)
        )
        ocr_pages = sum(1 for p in pages if getattr(p, "ocr_used", False))
        return {
            "document": updated_doc or doc,
            "ocr_pages": ocr_pages,
            "chunk_count": len(chunks),
        }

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
            return (
                min(self.settings.min_similarity_threshold, 0.10),
                min(self.settings.high_confidence_threshold, 0.24),
            )
        if self.embeddings.name.startswith("sentence_transformers:"):
            return (
                max(self.settings.min_similarity_threshold, 0.32),
                max(self.settings.high_confidence_threshold, 0.58),
            )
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

    def _hybrid_search(
        self,
        *,
        query_text: str,
        expansions: list[str],
        top_k: int,
        document_ids: Optional[list[str]] = None,
    ) -> list[RetrievedChunk]:
        """Recherche hybride (cosinus dense + boost lexical/acronymes) avec pénalité anti-diapos intercalaires."""
        query_vec = self._embed_query_cached(query_text)
        candidate_k = max(top_k * 4, 16)
        raw_hits = self.vector_store.search(
            query_embedding=query_vec, top_k=candidate_k, document_ids=document_ids
        )
        if not raw_hits:
            return []

        q_tokens = [
            t
            for t in _normalize_plain(query_text).split()
            if len(t) >= 3 and t not in _TITLE_MATCH_STOPWORDS
        ]
        q_token_set = set(q_tokens)
        expanded_phrases = [_normalize_plain(exp) for exp in expansions if len(_normalize_plain(exp)) >= 5]
        is_dense = self.embeddings.name.startswith("sentence_transformers:")

        reranked: list[RetrievedChunk] = []
        for chunk in raw_hits:
            text_clean = re.sub(r"\s+", " ", chunk.text or "").strip()
            chunk_norm = _normalize_plain(text_clean)
            title_norm = _normalize_plain(chunk.document_title)
            combined_tokens = set(f"{chunk_norm} {title_norm}".split())

            # Score lexical normalisé (exact + préfixe racine >= 4 car.)
            lex_score = 0.0
            if q_token_set:
                matched = 0.0
                for qt in q_token_set:
                    if qt in combined_tokens:
                        matched += 1.0
                    elif len(qt) >= 4 and any(
                        ct.startswith(qt) or (len(ct) >= 4 and qt.startswith(ct))
                        for ct in combined_tokens
                    ):
                        matched += 0.75
                lex_score = min(1.0, matched / len(q_token_set))

            phrase_bonus = 0.0
            for phrase in expanded_phrases:
                if phrase in chunk_norm:
                    phrase_bonus = max(phrase_bonus, 0.22)
                elif all(w in chunk_norm for w in phrase.split() if len(w) >= 4):
                    phrase_bonus = max(phrase_bonus, 0.14)

            dense = float(chunk.similarity_score)
            if lex_score > 0.0 or phrase_bonus > 0.0:
                if is_dense:
                    score = min(0.98, max(dense, dense * 0.72 + lex_score * 0.34 + phrase_bonus))
                else:
                    score = min(0.98, max(dense, dense * 0.85 + lex_score * 0.18 + phrase_bonus * 0.5))
            else:
                score = dense

            # Élimine le détournement par diapositives titres/intercalaires vides (< 45 car.)
            if _is_stub_slide(text_clean):
                score *= 0.38
            elif len(text_clean) < 85 and "\n" not in chunk.text and not re.search(r"[.!?:|=$]", text_clean):
                score *= 0.72

            reranked.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    document_title=chunk.document_title,
                    course_name=chunk.course_name,
                    page_number=chunk.page_number,
                    chunk_index=chunk.chunk_index,
                    text=chunk.text,
                    similarity_score=round(max(0.0, min(1.0, score)), 4),
                    ocr_used=bool(getattr(chunk, "ocr_used", False)),
                )
            )

        reranked.sort(key=lambda c: c.similarity_score, reverse=True)
        # Si on dispose de suffisamment de passages substantiels, relègue les stubs derrière
        substantive = [c for c in reranked if not _is_stub_slide(c.text)]
        if substantive:
            stubs = [c for c in reranked if _is_stub_slide(c.text)]
            reranked = substantive + stubs
        return reranked[:top_k]

    def _collect_overview_chunks(self, target_docs: list[dict[str, Any]], max_total: int = 6) -> list[RetrievedChunk]:
        """Collecte les pages d'introduction (contexte/objectifs) + conclusion des documents ciblés."""
        selected_chunks: list[RetrievedChunk] = []
        if not target_docs:
            return selected_chunks

        per_doc_intro = 4 if len(target_docs) == 1 else 2
        per_doc_outro = 2 if len(target_docs) == 1 else 1

        for doc in target_docs[:2]:
            raw_chunks = self.vector_store.get_document_chunks(doc["id"])
            if not raw_chunks:
                continue

            # Privilégie les passages substantiels (évite les pages de garde / sommaires résiduels)
            substantive = [
                c for c in raw_chunks
                if len(c.get("text", "").strip()) >= 120 and not _RESIDUAL_TOC_RE.search(c.get("text", ""))
            ]
            pool = substantive if substantive else raw_chunks

            # Pages 1-4 en priorité, complétées par les premiers passages substantiels d'introduction
            early_p1_4 = [c for c in pool if int(c["page_number"]) <= 4]
            intro_picks = early_p1_4[:per_doc_intro]
            if len(intro_picks) < per_doc_intro:
                seen_ids = {c["chunk_id"] for c in intro_picks}
                for c in pool:
                    if c["chunk_id"] not in seen_ids:
                        intro_picks.append(c)
                        seen_ids.add(c["chunk_id"])
                    if len(intro_picks) >= per_doc_intro:
                        break

            # Passages de conclusion en fin de document
            seen_ids = {c["chunk_id"] for c in intro_picks}
            outro_candidates = [c for c in pool[-6:] if c["chunk_id"] not in seen_ids]
            outro_picks = outro_candidates[-per_doc_outro:] if outro_candidates else []

            for c in intro_picks + outro_picks:
                selected_chunks.append(
                    RetrievedChunk(
                        chunk_id=c["chunk_id"],
                        document_id=doc["id"],
                        document_title=doc["title"],
                        course_name=doc["course_name"],
                        page_number=int(c["page_number"]),
                        chunk_index=int(c["chunk_index"]),
                        text=c["text"],
                        similarity_score=0.85,
                        ocr_used=bool(c.get("ocr_used", False)),
                    )
                )
                if len(selected_chunks) >= max_total:
                    return selected_chunks

        return selected_chunks

    def answer_question(
        self,
        *,
        question: str,
        conversation_id: Optional[str] = None,
        document_ids: Optional[list[str]] = None,
        top_k: Optional[int] = None,
        allow_general_knowledge: bool = False,
        tutor_mode: str = "direct",
        llm_mode: Optional[str] = None,
    ) -> dict[str, Any]:
        start_time = time.perf_counter()
        active_llm = self._resolve_llm(llm_mode)
        mode = "socratic" if str(tutor_mode).lower() == "socratic" else "direct"
        clean_q = question.strip()
        if len(clean_q) < 3:
            raise ValueError("La question doit contenir au moins 3 caractères.")

        # Gestion de la conversation dans SQLite + mémoire des 4 derniers tours
        if conversation_id:
            conv = self.repo.get_conversation(conversation_id)
            if not conv:
                conv = self.repo.create_conversation(title=clean_q, conv_id=conversation_id)
        else:
            conv = self.repo.create_conversation(title=clean_q)
        conv_id = conv["id"]

        prior_messages = self.repo.get_messages(conv_id)
        chat_history: list[dict[str, str]] = [
            {"role": m["role"], "content": m["content"]}
            for m in prior_messages[-12:]
            if m.get("role") in ("user", "assistant") and m.get("content")
        ]

        # Retrouve la dernière question de fond (hors salutations / hors refus) pour les suivis
        prev_topic_question: Optional[str] = None
        for i in range(len(prior_messages) - 1, -1, -1):
            msg = prior_messages[i]
            if msg.get("role") != "user":
                continue
            txt = (msg.get("content") or "").strip()
            if not txt or _detect_daily_chat(txt):
                continue
            # Vérifie si la réponse associée était un refus hors-corpus
            paired_assistant = (
                prior_messages[i + 1]
                if i + 1 < len(prior_messages) and prior_messages[i + 1].get("role") == "assistant"
                else None
            )
            if paired_assistant and paired_assistant.get("uncertainty_warning") and not paired_assistant.get("sources"):
                continue
            if paired_assistant and paired_assistant.get("confidence_score") is not None:
                min_th = self.effective_thresholds()[0]
                if float(paired_assistant["confidence_score"]) < min_th and paired_assistant.get("uncertainty_warning"):
                    continue
            prev_topic_question = txt
            if not _is_followup_question(txt):
                break

        self.repo.add_message(conversation_id=conv_id, role="user", content=clean_q)

        # Catalogue SQLite courant (respecte document_ids si un filtre est actif)
        all_docs = self.repo.list_documents()
        scoped_docs = (
            [d for d in all_docs if d["id"] in set(document_ids)]
            if document_ids
            else all_docs
        )
        available_doc_labels = [
            f"{d['title']} ({d['page_count']} pages, module : {d['course_name']})"
            for d in (scoped_docs or all_docs)
        ]

        is_en = _looks_english(clean_q)

        # 0) Mode opt-in explicite : Tuteur IA Connaissances Générales (hors-support)
        if allow_general_knowledge:
            try:
                answer = active_llm.generate_general_answer(
                    clean_q, chat_history=chat_history, tutor_mode=mode
                )
                used_llm_provider = active_llm.name
            except Exception as exc:
                logger.warning("Erreur fournisseur LLM en mode hors-support (%s), bascule notice.", exc)
                fallback = ExtractiveGroundedLLMProvider()
                answer = fallback.generate_general_answer(
                    clean_q, chat_history=chat_history, tutor_mode=mode
                )
                used_llm_provider = fallback.name

            latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
            assistant_msg = self.repo.add_message(
                conversation_id=conv_id,
                role="assistant",
                content=answer,
                sources=[],
                confidence_score=0.0,
                uncertainty_warning=None,
                latency_ms=latency_ms,
            )
            return {
                "conversation_id": conv_id,
                "message_id": assistant_msg["id"],
                "question": clean_q,
                "answer": answer,
                "confidence_level": "general",
                "confidence_score": 0.0,
                "uncertainty_flag": False,
                "uncertainty_warning": None,
                "knowledge_source": "general_ai_opt_in",
                "tutor_mode": mode,
                "sources": [],
                "latency_ms": latency_ms,
                "llm_provider": used_llm_provider,
            }

        # 1) Réponse naturelle aux salutations et messages du quotidien (sans refus RAG)
        daily_intent = _detect_daily_chat(clean_q)
        if daily_intent:
            answer = _build_daily_chat_reply(
                daily_intent, is_en=is_en, doc_count=len(scoped_docs or all_docs)
            )
            latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
            assistant_msg = self.repo.add_message(
                conversation_id=conv_id,
                role="assistant",
                content=answer,
                sources=[],
                confidence_score=1.0,
                uncertainty_warning=None,
                latency_ms=latency_ms,
            )
            return {
                "conversation_id": conv_id,
                "message_id": assistant_msg["id"],
                "question": clean_q,
                "answer": answer,
                "confidence_level": "high",
                "confidence_score": 1.0,
                "uncertainty_flag": False,
                "uncertainty_warning": None,
                "knowledge_source": "direct_chat",
                "tutor_mode": mode,
                "sources": [],
                "latency_ms": latency_ms,
                "llm_provider": "daily_chat_instant",
            }

        # 2) Méta-questions listant les cours/PDF disponibles -> lecture directe SQLite (<50 ms)
        if _is_document_list_question(clean_q):
            docs_to_show = scoped_docs if scoped_docs else all_docs
            if not docs_to_show:
                answer = (
                    "There are currently no PDF documents indexed in your library. Upload a PDF or click **Charger les 3 cours de démo** to get started."
                    if is_en
                    else "Aucun document PDF n'est actuellement indexé dans votre bibliothèque. Importez un PDF ou cliquez sur **Charger les 3 cours de démo**."
                )
            else:
                header = (
                    f"Here are the **{len(docs_to_show)}** indexed document(s) currently available in your library:\n\n"
                    if is_en
                    else f"Voici les **{len(docs_to_show)}** document(s) PDF actuellement indexés dans votre bibliothèque :\n\n"
                )
                bullets = "\n".join(
                    f"- **{d['title']}** — {d['page_count']} page{'s' if d['page_count'] > 1 else ''} ({d['course_name']})"
                    for d in docs_to_show
                )
                answer = header + bullets

            latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
            assistant_msg = self.repo.add_message(
                conversation_id=conv_id,
                role="assistant",
                content=answer,
                sources=[],
                confidence_score=1.0,
                uncertainty_warning=None,
                latency_ms=latency_ms,
            )
            return {
                "conversation_id": conv_id,
                "message_id": assistant_msg["id"],
                "question": clean_q,
                "answer": answer,
                "confidence_level": "high",
                "confidence_score": 1.0,
                "uncertainty_flag": False,
                "uncertainty_warning": None,
                "knowledge_source": "catalog",
                "tutor_mode": mode,
                "sources": [],
                "latency_ms": latency_ms,
                "llm_provider": "catalog_instant",
            }

        k = top_k or self.settings.default_top_k
        is_followup = bool(prev_topic_question and _is_followup_question(clean_q))
        raw_retrieval_query = f"{prev_topic_question} — {clean_q}" if is_followup else clean_q
        retrieval_query, query_expansions = _expand_academic_query(raw_retrieval_query)
        title_matched_docs = _match_documents_by_title(retrieval_query, scoped_docs)

        # 3) Questions de vue d'ensemble / résumé global -> intro (pages 1-4+) + conclusion
        if _is_overview_question(clean_q) and scoped_docs and not is_followup:
            target_docs = title_matched_docs
            if not target_docs:
                if len(scoped_docs) <= 2:
                    target_docs = scoped_docs
                else:
                    query_vec = self._embed_query_cached(clean_q)
                    probe = self.vector_store.search(
                        query_embedding=query_vec, top_k=2, document_ids=document_ids
                    )
                    if probe:
                        hit_doc = next((d for d in scoped_docs if d["id"] == probe[0].document_id), None)
                        target_docs = [hit_doc] if hit_doc else scoped_docs[:2]
                    else:
                        target_docs = scoped_docs[:2]

            overview_chunks = self._collect_overview_chunks(target_docs, max_total=6)
            if overview_chunks:
                try:
                    answer = active_llm.generate_rag_answer(
                        clean_q,
                        overview_chunks,
                        available_documents=available_doc_labels,
                        chat_history=chat_history,
                        tutor_mode=mode,
                    )
                    used_llm_provider = active_llm.name
                except Exception as exc:
                    logger.warning("Erreur fournisseur LLM (%s), bascule extractive.", exc)
                    fallback = ExtractiveGroundedLLMProvider()
                    answer = fallback.generate_rag_answer(
                        clean_q,
                        overview_chunks,
                        available_documents=available_doc_labels,
                        chat_history=chat_history,
                        tutor_mode=mode,
                    )
                    used_llm_provider = fallback.name

                sources_payload = [
                    {
                        "document_id": c.document_id,
                        "document_title": c.document_title,
                        "course_name": c.course_name,
                        "page_number": c.page_number,
                        "chunk_index": c.chunk_index,
                        "similarity_score": c.similarity_score,
                        "excerpt": c.text[:360] + ("..." if len(c.text) > 360 else ""),
                        "ocr_used": bool(getattr(c, "ocr_used", False)),
                    }
                    for c in overview_chunks
                ]
                latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
                assistant_msg = self.repo.add_message(
                    conversation_id=conv_id,
                    role="assistant",
                    content=answer,
                    sources=sources_payload,
                    confidence_score=0.88,
                    uncertainty_warning=None,
                    latency_ms=latency_ms,
                )
                return {
                    "conversation_id": conv_id,
                    "message_id": assistant_msg["id"],
                    "question": clean_q,
                    "answer": answer,
                    "confidence_level": "high",
                    "confidence_score": 0.88,
                    "uncertainty_flag": False,
                    "uncertainty_warning": None,
                    "knowledge_source": "rag_grounded",
                    "tutor_mode": mode,
                    "sources": sources_payload,
                    "latency_ms": latency_ms,
                    "llm_provider": used_llm_provider,
                }

        # 4) Recherche hybride (dense + lexical/acronymes + anti-stubs + priorité au titre)
        effective_doc_ids = (
            [d["id"] for d in title_matched_docs]
            if title_matched_docs
            else document_ids
        )
        retrieved = self._hybrid_search(
            query_text=retrieval_query,
            expansions=query_expansions,
            top_k=k,
            document_ids=effective_doc_ids,
        )
        if not retrieved and title_matched_docs and document_ids != effective_doc_ids:
            retrieved = self._hybrid_search(
                query_text=retrieval_query,
                expansions=query_expansions,
                top_k=k,
                document_ids=document_ids,
            )

        confidence_level, confidence_score, uncertainty_warning = self._compute_confidence(
            retrieved
        )

        # Si un suivi court (ex: "donne un exemple") dilue légèrement la similarité, ré-ancre sur la question précédente
        if confidence_level == "low" and is_followup and prev_topic_question:
            anchor_q, anchor_exp = _expand_academic_query(prev_topic_question)
            anchor_hits = self._hybrid_search(
                query_text=anchor_q,
                expansions=anchor_exp,
                top_k=k,
                document_ids=effective_doc_ids,
            )
            anchor_lvl, anchor_score, anchor_warn = self._compute_confidence(anchor_hits)
            if anchor_lvl != "low":
                retrieved = anchor_hits
                confidence_level, confidence_score, uncertainty_warning = (
                    anchor_lvl,
                    anchor_score,
                    anchor_warn,
                )

        used_llm_provider = active_llm.name

        # Ne jamais refuser de force une question valide ciblant un document dont le titre matche
        if confidence_level == "low" and title_matched_docs:
            supplement = self._collect_overview_chunks(title_matched_docs, max_total=4)
            seen = {c.chunk_id for c in retrieved}
            merged = list(retrieved[:2]) + [c for c in supplement if c.chunk_id not in seen]
            if merged:
                retrieved = merged[: max(k, 4)]
                confidence_level = "medium"
                confidence_score = max(confidence_score, 0.58)
                uncertainty_warning = None

        if confidence_level == "low":
            if not retrieved:
                answer = (
                    "There are no indexed course materials yet to answer this question. "
                    "Upload a PDF in the Sources panel, or click below if you want me to explain it using my general AI knowledge."
                    if is_en
                    else "Cette notion n'apparaît pas dans vos supports de cours importés (aucun PDF indexé). "
                    "Pour éviter toute hallucination, je ne l'invente pas — mais vous pouvez cliquer ci-dessous si vous souhaitez que je vous l'explique avec mes connaissances générales."
                )
            else:
                answer = (
                    "This topic does not appear in your uploaded course materials. "
                    "To prevent hallucination, I will not invent an answer from your slides — however, you can click below if you would like me to explain it using my general AI knowledge."
                    if is_en
                    else "Cette notion n'apparaît pas dans vos supports de cours importés. "
                    "Pour éviter toute hallucination, je ne l'invente pas à partir du cours — mais vous pouvez cliquer ci-dessous si vous souhaitez que je vous l'explique avec mes connaissances générales."
                )
                if is_en:
                    uncertainty_warning = (
                        "High uncertainty (out-of-corpus): this topic is not covered by the indexed course materials."
                    )
            used_sources = retrieved[:2]
            uncertainty_flag = True
            partial_coverage = False
            knowledge_source = "refusal"
        else:
            relevant = [
                c
                for c in retrieved
                if c.similarity_score >= self.effective_thresholds()[0] * 0.85
            ] or retrieved[:2]
            try:
                answer = active_llm.generate_rag_answer(
                    clean_q,
                    relevant,
                    available_documents=available_doc_labels,
                    chat_history=chat_history,
                    tutor_mode=mode,
                )
                used_llm_provider = active_llm.name
            except Exception as exc:
                logger.warning("Erreur fournisseur LLM (%s), bascule extractive.", exc)
                fallback = ExtractiveGroundedLLMProvider()
                answer = fallback.generate_rag_answer(
                    clean_q,
                    relevant,
                    available_documents=available_doc_labels,
                    chat_history=chat_history,
                    tutor_mode=mode,
                )
                used_llm_provider = fallback.name
            used_sources = relevant
            uncertainty_flag = False
            has_partial_tag = "[PARTIAL_OUT_OF_CORPUS]" in answer
            if has_partial_tag:
                answer = answer.replace("[PARTIAL_OUT_OF_CORPUS]", "").strip()
            partial_coverage = bool(has_partial_tag or confidence_level == "medium")
            knowledge_source = "rag_grounded"

        sources_payload = [
            {
                "document_id": c.document_id,
                "document_title": c.document_title,
                "course_name": c.course_name,
                "page_number": c.page_number,
                "chunk_index": c.chunk_index,
                "similarity_score": c.similarity_score,
                "excerpt": c.text[:360] + ("..." if len(c.text) > 360 else ""),
                "ocr_used": bool(getattr(c, "ocr_used", False)),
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
            "uncertainty_flag": uncertainty_flag,
            "partial_coverage": partial_coverage,
            "uncertainty_warning": uncertainty_warning,
            "knowledge_source": knowledge_source,
            "tutor_mode": mode,
            "sources": sources_payload,
            "latency_ms": latency_ms,
            "llm_provider": used_llm_provider,
        }

    # --- Échantillonnage de passages représentatifs pour Studio (Quiz, Flashcards, Visuels) ---

    def _sample_studio_chunks(
        self, document_ids: Optional[list[str]] = None, max_total: int = 10
    ) -> tuple[list[dict[str, Any]], list[RetrievedChunk]]:
        all_docs = self.repo.list_documents()
        target_docs = (
            [d for d in all_docs if d["id"] in set(document_ids)]
            if document_ids
            else all_docs
        )
        if not target_docs:
            return [], []

        sampled: list[RetrievedChunk] = []
        per_doc_budget = max(3, max_total // max(1, len(target_docs)))
        for doc in target_docs[:4]:
            raw_chunks = self.vector_store.get_document_chunks(doc["id"])
            substantive = [
                c
                for c in raw_chunks
                if not _is_stub_slide(c.get("text", ""))
                and len(c.get("text", "").strip()) >= 85
                and not _RESIDUAL_TOC_RE.search(c.get("text", ""))
            ]
            pool = substantive if substantive else raw_chunks
            if not pool:
                continue
            step = max(1, len(pool) // per_doc_budget)
            picks = pool[::step][:per_doc_budget]
            for c in picks:
                sampled.append(
                    RetrievedChunk(
                        chunk_id=c["chunk_id"],
                        document_id=doc["id"],
                        document_title=doc["title"],
                        course_name=doc["course_name"],
                        page_number=int(c["page_number"]),
                        chunk_index=int(c["chunk_index"]),
                        text=c["text"],
                        similarity_score=0.9,
                        ocr_used=bool(c.get("ocr_used", False)),
                    )
                )
        return target_docs, sampled[:max_total]

    # --- Génération dynamique de Quiz Exam ---

    def generate_quiz(
        self,
        *,
        document_ids: Optional[list[str]] = None,
        num_questions: int = 5,
        difficulty: str = "examen",
        llm_mode: Optional[str] = None,
    ) -> dict[str, Any]:
        """Génère un QCM dynamique (difficulté configurable) à partir des PDF sélectionnés."""
        start_time = time.perf_counter()
        active_llm = self._resolve_llm(llm_mode)
        target_docs, sampled = self._sample_studio_chunks(document_ids=document_ids, max_total=10)
        if not target_docs:
            raise ValueError("Aucun support de cours PDF n'est sélectionné pour générer le quiz.")
        if not sampled:
            raise ValueError("Les supports sélectionnés ne contiennent pas assez de contenu indexé pour créer un quiz.")

        try:
            questions = active_llm.generate_quiz(
                sampled, num_questions=num_questions, difficulty=difficulty
            )
            used_provider = active_llm.name
        except Exception as exc:
            logger.warning("Erreur LLM génération quiz (%s), bascule extractive.", exc)
            fallback = ExtractiveGroundedLLMProvider()
            questions = fallback.generate_quiz(
                sampled, num_questions=num_questions, difficulty=difficulty
            )
            used_provider = fallback.name

        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        return {
            "questions": questions,
            "source_titles": [d["title"] for d in target_docs],
            "difficulty": difficulty,
            "llm_provider": used_provider,
            "latency_ms": latency_ms,
        }

    # --- Génération de Flashcards 3D (Niveau Examen) ---

    def generate_flashcards(
        self,
        *,
        document_ids: Optional[list[str]] = None,
        num_cards: int = 8,
        llm_mode: Optional[str] = None,
    ) -> dict[str, Any]:
        """Génère 8 flashcards 3D profondes de niveau examen depuis les PDF actifs."""
        start_time = time.perf_counter()
        active_llm = self._resolve_llm(llm_mode)
        target_docs, sampled = self._sample_studio_chunks(document_ids=document_ids, max_total=12)
        if not target_docs:
            raise ValueError("Aucun support de cours PDF n'est sélectionné pour générer des flashcards.")
        if not sampled:
            raise ValueError("Les supports sélectionnés ne contiennent pas assez de contenu indexé.")

        try:
            cards = active_llm.generate_flashcards(sampled, num_cards=num_cards)
            used_provider = active_llm.name
        except Exception as exc:
            logger.warning("Erreur LLM génération flashcards (%s), bascule extractive.", exc)
            fallback = ExtractiveGroundedLLMProvider()
            cards = fallback.generate_flashcards(sampled, num_cards=num_cards)
            used_provider = fallback.name

        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        return {
            "cards": cards,
            "source_titles": [d["title"] for d in target_docs],
            "llm_provider": used_provider,
            "latency_ms": latency_ms,
        }

    # --- Formulaire Interactif (Anatomie des Formules & Dessin Live) ---

    def generate_formulas(
        self,
        *,
        document_ids: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        """Extrait les formules mathématiques clés et leur anatomie interactive depuis les PDF sélectionnés."""
        start_time = time.perf_counter()
        all_docs = self.repo.list_documents()
        target_docs = (
            [d for d in all_docs if d["id"] in set(document_ids)]
            if document_ids
            else all_docs
        )
        if not target_docs:
            raise ValueError("Aucun support de cours PDF n'est sélectionné pour le Formulaire Interactif.")

        # Privilégie les passages riches en équations LaTeX / symboles mathématiques / Vision OCR
        math_re = re.compile(r"(\$|\\frac|\\sum|\\ln|\\log|\\exp|\\sigma|\\beta|\\theta|\\alpha|=|\bprobabilit|\bsigmo|\blogit|\bgradient|\bloss\b|\brmse\b|\bf1\b)", re.IGNORECASE)
        prioritized: list[RetrievedChunk] = []
        fallback_pool: list[RetrievedChunk] = []
        for doc in target_docs[:4]:
            raw_chunks = self.vector_store.get_document_chunks(doc["id"])
            for c in raw_chunks:
                txt = c.get("text", "").strip()
                if _is_stub_slide(txt) or _RESIDUAL_TOC_RE.search(txt):
                    continue
                rc = RetrievedChunk(
                    chunk_id=c["chunk_id"],
                    document_id=doc["id"],
                    document_title=doc["title"],
                    course_name=doc["course_name"],
                    page_number=int(c["page_number"]),
                    chunk_index=int(c["chunk_index"]),
                    text=txt,
                    similarity_score=0.95 if math_re.search(txt) else 0.75,
                    ocr_used=bool(c.get("ocr_used", False)),
                )
                if math_re.search(txt) or rc.ocr_used:
                    prioritized.append(rc)
                else:
                    fallback_pool.append(rc)

        selected_chunks = (prioritized + fallback_pool)[:12]
        if not selected_chunks:
            _, selected_chunks = self._sample_studio_chunks(document_ids=document_ids, max_total=8)

        try:
            formulas = self.llm.generate_formulas(selected_chunks)
            used_provider = self.llm.name
        except Exception as exc:
            logger.warning("Erreur LLM extraction formules (%s), bascule banque de secours.", exc)
            fallback = ExtractiveGroundedLLMProvider()
            formulas = fallback.generate_formulas(selected_chunks)
            used_provider = fallback.name

        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        return {
            "formulas": formulas,
            "source_titles": [d["title"] for d in target_docs],
            "llm_provider": used_provider,
            "latency_ms": latency_ms,
        }

    # --- Graphe de Connaissances Interactif (POST /studio/mindmap) ---

    def generate_mindmap(
        self,
        *,
        document_ids: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        """Extrait un graphe de connaissances interactif (nœuds, formules, arêtes) depuis les PDF actifs."""
        start_time = time.perf_counter()
        target_docs, sampled = self._sample_studio_chunks(document_ids=document_ids, max_total=12)
        if not target_docs:
            raise ValueError("Aucun support de cours PDF n'est sélectionné pour générer le graphe de connaissances.")
        if not sampled:
            raise ValueError("Les supports sélectionnés ne contiennent pas assez de contenu indexé.")

        try:
            graph = self.llm.generate_mindmap(sampled)
            used_provider = self.llm.name
        except Exception as exc:
            logger.warning("Erreur LLM génération mindmap (%s), bascule graphe extractif.", exc)
            fallback = ExtractiveGroundedLLMProvider()
            graph = fallback.generate_mindmap(sampled)
            used_provider = fallback.name

        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        return {
            "title": graph["title"],
            "nodes": graph["nodes"],
            "edges": graph["edges"],
            "source_titles": [d["title"] for d in target_docs],
            "llm_provider": used_provider,
            "latency_ms": latency_ms,
        }

    # --- Podcast / Audio Overview IA à 2 animateurs (POST /studio/audio-script) ---

    def generate_audio_script(
        self,
        *,
        document_ids: Optional[list[str]] = None,
        language: str = "fr",
    ) -> dict[str, Any]:
        """Génère un dialogue audio pédagogique (Host A & Host B) à partir des PDF actifs."""
        start_time = time.perf_counter()
        lang = "en" if str(language).lower() == "en" else "fr"
        target_docs, sampled = self._sample_studio_chunks(document_ids=document_ids, max_total=12)
        if not target_docs:
            raise ValueError("Aucun support de cours PDF n'est sélectionné pour générer le podcast audio.")
        if not sampled:
            raise ValueError("Les supports sélectionnés ne contiennent pas assez de contenu indexé.")

        try:
            script = self.llm.generate_audio_script(sampled, language=lang)
            used_provider = self.llm.name
        except Exception as exc:
            logger.warning("Erreur LLM génération audio-script (%s), bascule script extractif.", exc)
            fallback = ExtractiveGroundedLLMProvider()
            script = fallback.generate_audio_script(sampled, language=lang)
            used_provider = fallback.name

        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        return {
            "title": script["title"],
            "subtitle": script["subtitle"],
            "turns": script["turns"],
            "estimated_seconds": script["estimated_seconds"],
            "source_titles": [d["title"] for d in target_docs],
            "llm_provider": used_provider,
            "latency_ms": latency_ms,
        }

    # --- Professeur IA Live (Leçon multi-scènes narrée + visuels synchronisés) ---

    def generate_live_lesson(
        self,
        *,
        prompt: str,
        conversation_history: Optional[list[dict[str, str]]] = None,
        document_ids: Optional[list[str]] = None,
        allow_general_knowledge: bool = True,
        language: str = "auto",
    ) -> dict[str, Any]:
        """Génère une leçon interactive multi-scènes (toutes disciplines) ancrée dans les PDF si pertinent."""
        start_time = time.perf_counter()
        clean_prompt = prompt.strip()
        if len(clean_prompt) < 2:
            raise ValueError("La demande doit contenir au moins 2 caractères.")

        lang = (
            ("en" if _looks_english(clean_prompt) else "fr")
            if language == "auto"
            else ("en" if language == "en" else "fr")
        )

        # Recherche PDF optionnelle : ancre uniquement si similarité au-dessus du seuil
        hits: list[RetrievedChunk] = []
        all_docs = self.repo.list_documents()
        if all_docs:
            expanded, expansions = _expand_academic_query(clean_prompt)
            raw_hits = self._hybrid_search(
                query_text=expanded,
                expansions=expansions,
                top_k=4,
                document_ids=document_ids,
            )
            min_th = self.effective_thresholds()[0]
            hits = [c for c in raw_hits if c.similarity_score >= min_th]

        if not hits and not allow_general_knowledge:
            raise ValueError(
                "Ce sujet n'apparaît pas dans vos PDF sélectionnés. Activez le mode Connaissances Générales pour l'enseigner librement."
            )

        grounding = "pdf_grounded" if hits else "general_knowledge"
        source_titles = list(dict.fromkeys(c.document_title for c in hits))

        try:
            lesson = self.llm.generate_live_lesson(
                clean_prompt,
                hits,
                conversation_history=conversation_history,
                language=lang,
            )
            used_provider = self.llm.name
        except Exception as exc:
            logger.warning("Erreur LLM leçon live (%s), bascule leçon structurée hors-ligne.", exc)
            fallback = ExtractiveGroundedLLMProvider()
            lesson = fallback.generate_live_lesson(
                clean_prompt,
                hits,
                conversation_history=conversation_history,
                language=lang,
            )
            used_provider = fallback.name

        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        return {
            "lesson_title": lesson["lesson_title"],
            "subject": lesson["subject"],
            "language": lesson.get("language", lang),
            "grounding": grounding,
            "source_titles": source_titles,
            "scenes": lesson["scenes"],
            "llm_provider": used_provider,
            "latency_ms": latency_ms,
        }

    # --- Projection 3D de l'Espace Vectoriel Sémantique (Labo 3D WebGL) ---

    def get_vector_space_3d(
        self,
        *,
        document_ids: Optional[list[str]] = None,
        query: Optional[str] = None,
        max_points: int = 48,
    ) -> dict[str, Any]:
        """Projette les passages des cours (+ vecteur requête live) en 3D via SVD/PCA + similarité cosinus."""
        start_time = time.perf_counter()
        all_docs = self.repo.list_documents()
        target_docs = (
            [d for d in all_docs if d["id"] in set(document_ids)]
            if document_ids
            else all_docs
        )
        palette = ["#818CF8", "#38BDF8", "#34D399", "#F472B6", "#FBBF24", "#A78BFA"]
        doc_colors = {d["id"]: palette[i % len(palette)] for i, d in enumerate(target_docs)}

        collected: list[dict[str, Any]] = []
        for doc in target_docs[:6]:
            raw_chunks = self.vector_store.get_document_chunks(doc["id"])
            substantive = [c for c in raw_chunks if not _is_stub_slide(c.get("text", ""))]
            pool = substantive if substantive else raw_chunks
            for c in pool:
                collected.append(
                    {
                        "id": c["chunk_id"],
                        "document_id": doc["id"],
                        "document_title": doc["title"],
                        "page_number": int(c["page_number"]),
                        "text": str(c.get("text", "")),
                        "color": doc_colors.get(doc["id"], "#818CF8"),
                    }
                )

        total_chunks = len(collected)
        if not collected:
            return {
                "points": [],
                "query_text": query.strip() if query else None,
                "total_chunks": 0,
                "latency_ms": round((time.perf_counter() - start_time) * 1000, 2),
            }

        step = max(1, len(collected) // max_points)
        sampled = collected[::step][:max_points]
        texts = [item["text"][:600] for item in sampled]
        mat = np.array(self.embeddings.embed_texts(texts), dtype=np.float32)

        clean_query = (query or "").strip() or None
        sims = np.zeros(len(sampled), dtype=np.float32)
        q_vec_arr: Optional[np.ndarray] = None

        if clean_query:
            expanded_q, _ = _expand_academic_query(clean_query)
            q_vec_arr = np.array(self._embed_query_cached(expanded_q), dtype=np.float32)
            q_norm = float(np.linalg.norm(q_vec_arr)) or 1.0
            row_norms = np.linalg.norm(mat, axis=1)
            row_norms = np.where(row_norms > 1e-8, row_norms, 1.0)
            sims = np.clip((mat @ q_vec_arr) / (row_norms * q_norm), 0.0, 1.0)
            full_mat = np.vstack([mat, q_vec_arr.reshape(1, -1)])
        else:
            full_mat = mat

        # Projection PCA 3D rapide par SVD centrée (pure NumPy)
        centered = full_mat - full_mat.mean(axis=0, keepdims=True)
        n_rows = centered.shape[0]
        if n_rows >= 3 and np.linalg.norm(centered) > 1e-6:
            u, s, _ = np.linalg.svd(centered, full_matrices=False)
            k_dim = min(3, u.shape[1])
            coords = u[:, :k_dim] * s[:k_dim]
            if k_dim < 3:
                coords = np.hstack([coords, np.zeros((n_rows, 3 - k_dim), dtype=np.float32)])
        else:
            angles = np.linspace(0, 2 * np.pi, max(1, n_rows), endpoint=False)
            coords = np.column_stack([np.cos(angles), np.sin(angles) * 0.6, np.sin(angles * 2) * 0.5])

        max_abs = float(np.max(np.abs(coords))) or 1.0
        coords = (coords / max_abs) * 3.6

        points: list[dict[str, Any]] = []
        for idx, item in enumerate(sampled):
            clean_txt = re.sub(r"\s+", " ", item["text"]).strip()
            points.append(
                {
                    "id": item["id"],
                    "label": f"{item['document_title'][:26]} · p.{item['page_number']}",
                    "document_id": item["document_id"],
                    "document_title": item["document_title"],
                    "page_number": item["page_number"],
                    "excerpt": clean_txt[:220] + ("…" if len(clean_txt) > 220 else ""),
                    "x": round(float(coords[idx, 0]), 4),
                    "y": round(float(coords[idx, 1]), 4),
                    "z": round(float(coords[idx, 2]), 4),
                    "similarity": round(float(sims[idx]), 4),
                    "is_query": False,
                    "color": item["color"],
                }
            )

        if clean_query and q_vec_arr is not None:
            q_coord = coords[-1]
            points.append(
                {
                    "id": "__query__",
                    "label": f"Requête : {clean_query[:38]}",
                    "document_id": "__query__",
                    "document_title": "Vecteur Requête",
                    "page_number": 0,
                    "excerpt": clean_query,
                    "x": round(float(q_coord[0]), 4),
                    "y": round(float(q_coord[1]), 4),
                    "z": round(float(q_coord[2]), 4),
                    "similarity": 1.0,
                    "is_query": True,
                    "color": "#FBBF24",
                }
            )

        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        return {
            "points": points,
            "query_text": clean_query,
            "total_chunks": total_chunks,
            "latency_ms": latency_ms,
        }

    # --- Nano Banana Visual Canvas (Infographies & Schémas) ---

    def generate_visual(
        self,
        *,
        topic: str,
        document_ids: Optional[list[str]] = None,
        style: str = "infographie",
    ) -> dict[str, Any]:
        """Génère un visuel pédagogique (Nano Banana Gemini Image ou SVG futuriste 1200x700)."""
        start_time = time.perf_counter()
        clean_topic = topic.strip()
        if len(clean_topic) < 2:
            raise ValueError("Le sujet du visuel doit contenir au moins 2 caractères.")

        expanded_topic, expansions = _expand_academic_query(clean_topic)
        raw_hits = self._hybrid_search(
            query_text=expanded_topic,
            expansions=expansions,
            top_k=5,
            document_ids=document_ids,
        )
        # Filtre strict de pertinence : ne jamais coller du texte PDF hors-sujet sur un sujet hors-corpus
        min_th = self.effective_thresholds()[0]
        hits = [c for c in raw_hits if c.similarity_score >= min_th]

        try:
            visual = self.llm.generate_visual(clean_topic, hits, style=style)
        except Exception as exc:
            logger.warning("Erreur génération visuelle (%s), bascule Vector Canvas déterministe.", exc)
            fallback = ExtractiveGroundedLLMProvider()
            visual = fallback.generate_visual(clean_topic, hits, style=style)

        source_titles = list(dict.fromkeys(c.document_title for c in hits))
        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        return {
            "topic": clean_topic,
            "style": style,
            "media_type": visual["media_type"],
            "data_url": visual["data_url"],
            "caption": visual["caption"],
            "engine_label": visual["engine_label"],
            "source_titles": source_titles,
            "latency_ms": latency_ms,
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
        self,
        document_id: str,
        detail_level: str = "medium",
        llm_mode: Optional[str] = None,
    ) -> dict[str, Any]:
        start_time = time.perf_counter()
        active_llm = self._resolve_llm(llm_mode)
        doc = self.repo.get_document(document_id)
        if not doc:
            raise DocumentNotFoundError(f"Document introuvable : {document_id}")

        chunks = self.vector_store.get_document_chunks(document_id)
        full_text = "\n\n".join(c["text"] for c in chunks)
        if not full_text.strip():
            raise ValueError("Le document ne contient aucun texte indexé.")

        try:
            summary = active_llm.generate_summary(doc["title"], full_text, detail_level)
            used_provider = active_llm.name
        except Exception as exc:
            logger.warning("Erreur LLM résumé (%s), bascule extractive.", exc)
            fallback = ExtractiveGroundedLLMProvider()
            summary = fallback.generate_summary(
                doc["title"], full_text, detail_level
            )
            used_provider = fallback.name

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
            "llm_provider": used_provider,
        }

    # --- Recommandations de ressources ---

    def recommend_resources(self, topic: str, top_k: int = 5) -> dict[str, Any]:
        start_time = time.perf_counter()
        clean_topic = topic.strip()
        if len(clean_topic) < 2:
            raise ValueError("Le sujet de recommandation doit contenir au moins 2 caractères.")

        query_vec = self._embed_query_cached(clean_topic)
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
