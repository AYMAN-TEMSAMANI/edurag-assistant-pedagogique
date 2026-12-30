"""Configuration centralisée de l'application Assistant Pédagogique RAG."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _load_dotenv(env_path: Path) -> None:
    """Charge un fichier .env simple sans dépendance externe obligatoire."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


BASE_DIR = Path(__file__).resolve().parent.parent
_load_dotenv(BASE_DIR / ".env")


@dataclass
class Settings:
    """Paramètres globaux configurables via variables d'environnement."""

    # Application
    app_name: str = field(
        default_factory=lambda: os.getenv(
            "APP_NAME", "Assistant Pédagogique Intelligent (RAG)"
        )
    )
    app_version: str = field(default_factory=lambda: os.getenv("APP_VERSION", "1.0.0"))
    environment: str = field(default_factory=lambda: os.getenv("ENVIRONMENT", "development"))

    # Sécurité API (optionnelle : si vide, l'authentification par clé est désactivée)
    api_key: str = field(default_factory=lambda: os.getenv("API_KEY", ""))
    max_upload_size_mb: int = field(
        default_factory=lambda: int(os.getenv("MAX_UPLOAD_SIZE_MB", "25"))
    )

    # Stockage & Données
    data_dir: Path = field(
        default_factory=lambda: Path(os.getenv("DATA_DIR", str(BASE_DIR / "data")))
    )
    uploads_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv("UPLOADS_DIR", str(BASE_DIR / "data" / "uploads"))
        )
    )
    sqlite_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("SQLITE_PATH", str(BASE_DIR / "data" / "assistant.db"))
        )
    )
    chroma_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv("CHROMA_DIR", str(BASE_DIR / "data" / "chroma_db"))
        )
    )
    chroma_collection: str = field(
        default_factory=lambda: os.getenv("CHROMA_COLLECTION", "course_documents")
    )

    # Pipeline RAG (Chunking & Retrieval)
    chunk_size: int = field(default_factory=lambda: int(os.getenv("CHUNK_SIZE", "700")))
    chunk_overlap: int = field(default_factory=lambda: int(os.getenv("CHUNK_OVERLAP", "120")))
    default_top_k: int = field(default_factory=lambda: int(os.getenv("DEFAULT_TOP_K", "4")))
    min_similarity_threshold: float = field(
        default_factory=lambda: float(os.getenv("MIN_SIMILARITY_THRESHOLD", "0.22"))
    )
    high_confidence_threshold: float = field(
        default_factory=lambda: float(os.getenv("HIGH_CONFIDENCE_THRESHOLD", "0.45"))
    )

    # Fournisseurs IA (Embeddings & LLM)
    vector_store_backend: str = field(
        default_factory=lambda: os.getenv("VECTOR_STORE_BACKEND", "auto")
    )  # auto | chroma | local
    embedding_provider: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_PROVIDER", "auto")
    )  # auto | sentence_transformers | ollama | openai | tfidf
    embedding_model: str = field(
        default_factory=lambda: os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )
    )

    llm_provider: str = field(
        default_factory=lambda: os.getenv("LLM_PROVIDER", "auto")
    )  # auto | openai | gemini | ollama | extractive
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "llama-3.3-70b-versatile"))
    llm_base_url: str = field(
        default_factory=lambda: os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
    )
    llm_api_key: str = field(default_factory=lambda: os.getenv("LLM_API_KEY", ""))
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    gemini_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    )
    ollama_base_url: str = field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    )
    ollama_model: str = field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "llama3.1"))
    ollama_local_model: str = field(
        default_factory=lambda: os.getenv("OLLAMA_LOCAL_MODEL", "edurag-local")
    )
    ollama_base_model: str = field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_MODEL", "qwen2.5:1.5b")
    )
    ollama_timeout_seconds: int = field(
        default_factory=lambda: int(os.getenv("OLLAMA_TIMEOUT_SECONDS", "150"))
    )
    default_approach: str = field(
        default_factory=lambda: os.getenv("DEFAULT_LLM_APPROACH", "gemini")
    )  # gemini | local
    lora_adapter_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv(
                "LORA_ADAPTER_DIR",
                str(BASE_DIR / "models" / "edurag-qwen2.5-1.5b-lora"),
            )
        )
    )
    mlflow_tracking_uri: str = field(
        default_factory=lambda: os.getenv(
            "MLFLOW_TRACKING_URI", f"sqlite:///{(BASE_DIR / 'mlflow.db').as_posix()}"
        )
    )
    llm_temperature: float = field(
        default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0.15"))
    )
    llm_timeout_seconds: int = field(
        default_factory=lambda: int(os.getenv("LLM_TIMEOUT_SECONDS", "45"))
    )

    # URL Backend utilisée par Streamlit
    api_base_url: str = field(
        default_factory=lambda: os.getenv("API_BASE_URL", "http://localhost:8000")
    )

    def ensure_directories(self) -> None:
        """Crée les répertoires de données nécessaires s'ils n'existent pas."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    """Retourne une instance fraîche de Settings."""
    settings = Settings()
    settings.ensure_directories()
    return settings
