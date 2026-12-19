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


class LoadSamplesResponse(BaseModel):
    message: str
    loaded_count: int
    skipped_count: int
    loaded_documents: list[DocumentMetadata]
    skipped_filenames: list[str]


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
    ocr_used: bool = False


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
    allow_general_knowledge: bool = Field(
        default=False,
        description="Opt-in explicite autorisant le tuteur IA à répondre hors-support avec ses connaissances générales.",
    )


class QuestionResponse(BaseModel):
    conversation_id: str
    message_id: str
    question: str
    answer: str
    confidence_level: Literal["high", "medium", "low", "general"]
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    uncertainty_flag: bool = False
    partial_coverage: bool = False
    uncertainty_warning: Optional[str] = None
    knowledge_source: Literal[
        "rag_grounded", "general_ai_opt_in", "direct_chat", "catalog", "refusal"
    ] = "rag_grounded"
    sources: list[SourcePassage]
    latency_ms: float
    llm_provider: str


class QuizRequest(BaseModel):
    document_ids: Optional[list[str]] = Field(
        default=None,
        description="Identifiants des supports PDF sur lesquels générer le quiz.",
    )
    num_questions: int = Field(default=5, ge=2, le=8)
    difficulty: Literal["facile", "examen", "difficile"] = Field(
        default="examen",
        description="Niveau de difficulté du quiz : facile, examen ou difficile.",
    )


class QuizQuestion(BaseModel):
    question: str
    options: list[str]
    correct_index: int = Field(..., ge=0, le=3)
    explanation: str
    source_hint: Optional[str] = None


class QuizResponse(BaseModel):
    questions: list[QuizQuestion]
    source_titles: list[str]
    difficulty: str = "examen"
    llm_provider: str
    latency_ms: float


class FlashcardsRequest(BaseModel):
    document_ids: Optional[list[str]] = Field(
        default=None,
        description="Identifiants des supports PDF sur lesquels générer les flashcards 3D.",
    )
    num_cards: int = Field(default=8, ge=3, le=12)


class FlashcardItem(BaseModel):
    id: str = "fc_1"
    category: str = "Concept"
    difficulty: str = "Examen"
    question: str
    hint: Optional[str] = None
    answer: str
    key_takeaway: Optional[str] = None
    source_page: Optional[str] = None
    # Alias rétrocompatibles
    front: str = ""
    back: str = ""
    source_hint: Optional[str] = None


class FlashcardsResponse(BaseModel):
    cards: list[FlashcardItem]
    source_titles: list[str]
    llm_provider: str
    latency_ms: float


class FormulasRequest(BaseModel):
    document_ids: Optional[list[str]] = Field(
        default=None,
        description="Identifiants des supports PDF dont extraire le formulaire interactif.",
    )


class FormulaParameter(BaseModel):
    symbol_latex: str
    name: str
    color: str = "#818CF8"
    role: str
    range_or_unit: str = "ℝ"
    effect_when_increased: str


class FormulaInteractiveParam(BaseModel):
    name: str
    label: str
    min: float = -3.0
    max: float = 3.0
    step: float = 0.1
    default: float = 1.0


class FormulaVisualSpec(BaseModel):
    type: Literal[
        "sigmoid", "logit", "likelihood", "linear", "gradient", "normal", "kfold", "generic_diagram"
    ] = "sigmoid"
    interactive_param: FormulaInteractiveParam
    annotations: list[str] = Field(default_factory=list)


class FormulaItem(BaseModel):
    id: str = "fm_1"
    title: str
    formula_latex: str
    intuitive_summary: str
    source_page: Optional[str] = None
    parameters: list[FormulaParameter]
    visual: FormulaVisualSpec


class FormulasResponse(BaseModel):
    formulas: list[FormulaItem]
    source_titles: list[str]
    llm_provider: str
    latency_ms: float


class VisualRequest(BaseModel):
    topic: str = Field(..., min_length=2, max_length=1500, description="Sujet ou prompt du visuel pédagogique.")
    document_ids: Optional[list[str]] = Field(default=None, description="Supports PDF de référence.")
    style: Literal["infographie", "schema_architecture", "mindmap", "fiche_formules"] = Field(
        default="infographie",
        description="Style visuel souhaité.",
    )


class VisualResponse(BaseModel):
    topic: str
    style: str
    media_type: Literal["image/png", "image/svg+xml"]
    data_url: str
    caption: str
    engine_label: str
    source_titles: list[str]
    latency_ms: float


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
