"""Dépendances FastAPI : injection du service RAG et vérification optionnelle de la clé API."""

from __future__ import annotations

from fastapi import Header, HTTPException, Request, status

from src.services.rag_service import RAGService


def get_rag_service(request: Request) -> RAGService:
    """Récupère l'instance RAGService attachée à l'état de l'application FastAPI."""
    return request.app.state.rag_service


def verify_api_key(
    request: Request,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> None:
    """Vérifie l'en-tête X-API-Key uniquement si API_KEY est configurée dans .env."""
    expected_key: str = request.app.state.settings.api_key
    if expected_key and x_api_key != expected_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Clé API manquante ou invalide (en-tête X-API-Key requis).",
        )
