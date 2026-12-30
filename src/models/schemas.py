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


class ApproachInfo(BaseModel):
    id: Literal["gemini", "local"]
    label: str
    provider: str
    model: str
    available: bool
    is_default: bool = False
    details: str
    model_size_gb: float = 0.0
    finetuned_adapter_ready: bool = False


class ApproachesStatusResponse(BaseModel):
    default_approach: Literal["gemini", "local"]
    active_llm_provider: str
    approaches: list[ApproachInfo]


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
    tutor_mode: Literal["direct", "socratic"] = Field(
        default="direct",
        description="Style pédagogique : direct (réponse complète) ou socratic (guidage socratique étape par étape).",
    )
    llm_mode: Optional[Literal["gemini", "local"]] = Field(
        default=None,
        description="Approche Dual-Mode : 'gemini' (Cloud API) ou 'local' (Qwen2.5-1.5B Fine-tuné via Ollama).",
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
    tutor_mode: Literal["direct", "socratic"] = "direct"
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
    llm_mode: Optional[Literal["gemini", "local"]] = Field(
        default=None,
        description="Approche Dual-Mode : 'gemini' ou 'local'.",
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
    llm_mode: Optional[Literal["gemini", "local"]] = Field(
        default=None,
        description="Approche Dual-Mode : 'gemini' ou 'local'.",
    )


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
    style: Literal[
        "editorial_3d",
        "schema_scientifique",
        "minimaliste_apple",
        "vector_svg",
        "infographie",
        "schema_architecture",
        "mindmap",
        "fiche_formules",
    ] = Field(
        default="editorial_3d",
        description="Style visuel : editorial_3d, schema_scientifique, minimaliste_apple, vector_svg (ou aliases rétrocompatibles).",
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


class MindmapRequest(BaseModel):
    document_ids: Optional[list[str]] = Field(
        default=None,
        description="Supports PDF utilisés pour construire le graphe de connaissances.",
    )


class MindmapNode(BaseModel):
    id: str
    label: str
    category: str = "Concept"
    summary: str
    formula_latex: Optional[str] = None
    source_page: Optional[str] = None
    level: int = Field(default=1, ge=0, le=3)
    color: str = "#818CF8"


class MindmapEdge(BaseModel):
    source: str
    target: str
    relation: str = "relie"


class MindmapResponse(BaseModel):
    title: str
    nodes: list[MindmapNode]
    edges: list[MindmapEdge]
    source_titles: list[str]
    llm_provider: str
    latency_ms: float


class AudioScriptRequest(BaseModel):
    document_ids: Optional[list[str]] = Field(
        default=None,
        description="Supports PDF utilisés pour générer le podcast pédagogique à 2 animateurs.",
    )
    language: Literal["fr", "en"] = Field(
        default="fr",
        description="Langue du script audio (fr ou en).",
    )


class AudioTurn(BaseModel):
    speaker: Literal["Host A", "Host B"]
    name: str
    text: str


class AudioScriptResponse(BaseModel):
    title: str
    subtitle: str
    turns: list[AudioTurn]
    estimated_seconds: int
    source_titles: list[str]
    llm_provider: str
    latency_ms: float


class VectorSpaceRequest(BaseModel):
    document_ids: Optional[list[str]] = Field(
        default=None,
        description="Filtrer la projection 3D sur certains documents.",
    )
    query: Optional[str] = Field(
        default=None,
        max_length=500,
        description="Requête optionnelle à projeter dans l'espace vectoriel 3D.",
    )
    max_points: int = Field(default=48, ge=4, le=120)


class VectorSpacePoint(BaseModel):
    id: str
    label: str
    document_id: str
    document_title: str
    page_number: int
    excerpt: str
    x: float
    y: float
    z: float
    similarity: float = Field(default=0.0, ge=0.0, le=1.0)
    is_query: bool = False
    color: str = "#818CF8"


class VectorSpaceResponse(BaseModel):
    points: list[VectorSpacePoint]
    query_text: Optional[str] = None
    total_chunks: int
    latency_ms: float


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=3500, description="Texte à synthétiser en audio neural.")
    lang: Literal["fr", "en"] = Field(default="fr", description="Langue de synthèse vocale (fr ou en).")
    voice_role: Literal["professor", "host_a", "host_b"] = Field(
        default="professor",
        description="Personnalité vocale : professor, host_a (Alex) ou host_b (Maya).",
    )
    rate: float = Field(default=1.0, ge=0.75, le=1.6, description="Vitesse de diction (0.75 à 1.6).")


class LiveLessonRequest(BaseModel):
    prompt: str = Field(..., min_length=2, max_length=1500, description="Question ou sujet parlé/écrit pour le Professeur IA Live.")
    conversation_history: Optional[list[dict[str, str]]] = Field(
        default=None,
        description="Historique récent de la session vocale live.",
    )
    document_ids: Optional[list[str]] = Field(
        default=None,
        description="Supports PDF optionnels pour ancrer la leçon si pertinent.",
    )
    allow_general_knowledge: bool = Field(
        default=True,
        description="Autorise le Professeur Live à enseigner n'importe quelle discipline (Maths, Physique, Histoire, Littérature, Info, Bio).",
    )
    language: Literal["fr", "en", "auto"] = Field(
        default="auto",
        description="Langue souhaitée (auto détecte la langue de la question).",
    )


class LiveLessonStage(BaseModel):
    kind: Literal[
        "math_curve",
        "3d_surface",
        "physics_sim",
        "history_timeline",
        "literature_stage",
        "concept_flow",
    ] = "concept_flow"
    preset: Optional[str] = None
    title: Optional[str] = None
    subtitle: Optional[str] = None
    params: dict = Field(default_factory=dict)
    items: list[dict] = Field(default_factory=list)
    quote: Optional[str] = None
    author: Optional[str] = None
    work: Optional[str] = None
    active_index: int = 0


class LiveLessonScene(BaseModel):
    id: str = "beat_1"
    title: str
    spoken_text: str
    key_points: list[str] = Field(default_factory=list)
    formula_latex: Optional[str] = None
    stage: LiveLessonStage


class LiveLessonResponse(BaseModel):
    lesson_title: str
    subject: str
    language: Literal["fr", "en"] = "fr"
    grounding: Literal["pdf_grounded", "general_knowledge"] = "general_knowledge"
    source_titles: list[str] = Field(default_factory=list)
    scenes: list[LiveLessonScene]
    llm_provider: str
    latency_ms: float


class SummaryRequest(BaseModel):
    document_id: str = Field(..., min_length=1, description="Identifiant du document à résumer.")
    detail_level: Literal["short", "medium", "detailed"] = Field(
        default="medium",
        description="Niveau de détail du résumé : short, medium ou detailed.",
    )
    llm_mode: Optional[Literal["gemini", "local"]] = Field(
        default=None,
        description="Approche Dual-Mode : 'gemini' ou 'local'.",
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
    llm_provider: str = ""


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
