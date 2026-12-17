"""Schémas Pydantic v2 pour la validation des requêtes et réponses de l'API REST."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    app_name: str
    version: str
    vector_store: str
    embedding_provider: str
    llm_provider: str
    indexed_documents: int
    indexed_chunks: int


class DocumentMetadata(BaseModel):
    id: str
    filename: str
    title: str
    course_name: str
    page_count: int
    chunk_count: int
    file_size_bytes: int
    uploaded_at: str


class DocumentUploadResponse(BaseModel):
    message: str
    document: DocumentMetadata


class DocumentDetailResponse(BaseModel):
    document: DocumentMetadata
    preview_chunks: list[dict]


class DeleteDocumentResponse(BaseModel):
    message: str
    deleted_document_id: str
    deleted_chunks: int


class SourcePassage(BaseModel):
    document_id: str
    document_title: str
    course_name: str
    page_number: int
    chunk_index: int
    similarity_score: float = Field(..., ge=0.0, le=1.0)
    excerpt: str


class QuestionRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        description="Question pédagogique posée par l'étudiant.",
        examples=["Qu'est-ce que l'architecture RAG et quels sont ses avantages ?"],
    )
    conversation_id: Optional[str] = Field(
        default=None,
        description="Identifiant de conversation existante pour conserver l'historique.",
    )
    document_ids: Optional[list[str]] = Field(
        default=None,
        description="Filtrer la recherche sur une liste spécifique d'identifiants de cours.",
    )
    top_k: int = Field(
        default=4,
        ge=1,
        le=10,
        description="Nombre maximal de passages pertinents à récupérer.",
    )


class QuestionResponse(BaseModel):
    conversation_id: str
    message_id: str
    question: str
    answer: str
    confidence_level: Literal["high", "medium", "low"]
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    uncertainty_warning: Optional[str] = None
    sources: list[SourcePassage]
    latency_ms: float
    llm_provider: str


class SummaryRequest(BaseModel):
    document_id: str = Field(..., min_length=1, description="Identifiant du document à résumer.")
    detail_level: Literal["short", "medium", "detailed"] = Field(
        default="medium",
        description="Niveau de détail du résumé : short, medium ou detailed.",
    )


class SummaryResponse(BaseModel):
    document_id: str
    document_title: str
    course_name: str
    detail_level: str
    summary: str
    key_concepts: list[str]
    page_count: int
    latency_ms: float


class RecommendationRequest(BaseModel):
    topic: str = Field(
        ...,
        min_length=2,
        max_length=1000,
        description="Notion, chapitre ou question pour laquelle recommander des ressources.",
        examples=["Validation croisée et surapprentissage"],
    )
    top_k: int = Field(default=5, ge=1, le=10)


class RecommendedResource(BaseModel):
    document_id: str
    document_title: str
    course_name: str
    page_number: int
    relevance_score: float = Field(..., ge=0.0, le=1.0)
    reason: str
    excerpt: str


class RecommendationResponse(BaseModel):
    topic: str
    recommendations: list[RecommendedResource]
    study_tip: str
    latency_ms: float


class ConversationSummary(BaseModel):
    id: str
    title: str
    message_count: int
    created_at: str
    updated_at: str


class MessageRecord(BaseModel):
    id: str
    conversation_id: str
    role: Literal["user", "assistant"]
    content: str
    sources: list[SourcePassage] = Field(default_factory=list)
    confidence_score: Optional[float] = None
    uncertainty_warning: Optional[str] = None
    latency_ms: Optional[float] = None
    created_at: str


class ConversationDetailResponse(BaseModel):
    conversation: ConversationSummary
    messages: list[MessageRecord]


class FeedbackRequest(BaseModel):
    rating: Literal[-1, 1] = Field(
        ..., description="Note de l'étudiant : 1 (utile) ou -1 (à améliorer)."
    )
    comment: Optional[str] = Field(default=None, max_length=500)


class FeedbackResponse(BaseModel):
    message: str
    message_id: str
    rating: int
