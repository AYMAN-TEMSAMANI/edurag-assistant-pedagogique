"""Application FastAPI exposant les services intelligents de l'assistant pédagogique RAG."""

from __future__ import annotations

import logging
import time
from typing import Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from src.ai.llm import ExtractiveGroundedLLMProvider, clean_text_for_speech
from src.ai.pdf_parser import PDFExtractionError
from src.api.dependencies import get_rag_service, verify_api_key
from src.config import BASE_DIR, Settings, get_settings
from src.models.schemas import (
    ApproachesStatusResponse,
    AudioScriptRequest,
    AudioScriptResponse,
    ConversationDetailResponse,
    ConversationSummary,
    DeleteDocumentResponse,
    DocumentDetailResponse,
    DocumentMetadata,
    DocumentUploadResponse,
    FeedbackRequest,
    FeedbackResponse,
    FlashcardsRequest,
    FlashcardsResponse,
    FormulasRequest,
    FormulasResponse,
    FormulaItem,
    HealthResponse,
    LiveLessonRequest,
    LiveLessonResponse,
    LoadSamplesResponse,
    MindmapRequest,
    MindmapResponse,
    QuestionRequest,
    QuestionResponse,
    QuizRequest,
    QuizResponse,
    RecommendationRequest,
    RecommendationResponse,
    SummaryRequest,
    SummaryResponse,
    TTSRequest,
    VectorSpaceRequest,
    VectorSpaceResponse,
    VisualRequest,
    VisualResponse,
)
from src.services.rag_service import (
    DocumentNotFoundError,
    DuplicateDocumentError,
    RAGService,
)

logger = logging.getLogger(__name__)
FRONTEND_STUDIO_HTML = BASE_DIR / "frontend" / "edurag_notebook_studio.html"


class StageControlSchema(BaseModel):
    name: str
    label: str
    min: float
    max: float
    step: float
    default: float
    unit: str = ""


class StageFormulaParamSchema(BaseModel):
    symbol_latex: str
    name: str
    color: str = "#818CF8"
    role: str = ""
    effect_when_increased: str = ""


class StageFormulaSchema(BaseModel):
    title: str
    formula_latex: str
    intuitive_summary: str = ""
    parameters: list[StageFormulaParamSchema] = Field(default_factory=list)


class GenerateStageRequest(BaseModel):
    topic: Optional[str] = Field(default=None, max_length=240)
    document_ids: Optional[list[str]] = Field(default=None)
    mode: str = Field(default="auto", pattern="^(3d|2d|auto)$")


class GenerateStageResponse(BaseModel):
    topic: str
    title: str
    subject_domain: str
    render_mode: str = "3d"
    description: str
    formulas: list[StageFormulaSchema] = Field(default_factory=list)
    controls: list[StageControlSchema] = Field(default_factory=list)
    scene_code: str
    source_titles: list[str] = Field(default_factory=list)
    llm_provider: str
    latency_ms: float


class AdaptiveFormulasRequest(BaseModel):
    document_ids: Optional[list[str]] = Field(default=None)
    topic: Optional[str] = Field(default=None, max_length=240)


class AdaptiveFormulaItem(FormulaItem):
    svg_diagram: Optional[str] = None


class AdaptiveFormulasResponse(BaseModel):
    formulas: list[AdaptiveFormulaItem]
    topic: Optional[str] = None
    source_titles: list[str] = Field(default_factory=list)
    llm_provider: str
    latency_ms: float


def create_app(
    settings: Optional[Settings] = None,
    rag_service: Optional[RAGService] = None,
) -> FastAPI:
    """Fabrique l'instance FastAPI (permet l'isolation complète lors des tests automatisés)."""
    cfg = settings or get_settings()
    service = rag_service or RAGService(cfg)

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description=(
            "API REST de l'Assistant Pédagogique Intelligent (Projet 01 – Module Développement "
            "d'Applications Intelligentes). Permet l'ingestion de supports PDF, la recherche "
            "documentaire RAG sourcée avec gestion d'incertitude, la génération de résumés, "
            "les recommandations de ressources et le suivi d'historique."
        ),
        openapi_tags=[
            {"name": "Système", "description": "État de santé et configuration active."},
            {"name": "Documents", "description": "Import, consultation et suppression des supports PDF."},
            {"name": "Assistant RAG", "description": "Questions-réponses sourcées, résumés et recommandations."},
            {"name": "Historique", "description": "Gestion des conversations et feedbacks étudiants."},
        ],
    )

    app.state.settings = cfg
    app.state.rag_service = service
    app.state.embedding_provider = service.embeddings

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        parts: list[str] = []
        for err in exc.errors():
            loc = ".".join(str(x) for x in err.get("loc", []) if x != "body")
            msg = err.get("msg", "Valeur invalide")
            parts.append(f"{loc} : {msg}" if loc else msg)
        detail = "Requête invalide — " + " ; ".join(parts) if parts else "Données de requête invalides."
        return JSONResponse(
            status_code=422,
            content={"detail": detail},
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        logger.exception("Erreur interne non gérée sur %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": f"Erreur interne du serveur : {exc}"},
        )

    @app.middleware("http")
    async def add_process_time_header(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
        return response

    # --- Système & Interface ---

    @app.get("/", include_in_schema=False)
    def serve_notebook_studio() -> FileResponse:
        """Sert l'interface web Notebook Studio directement depuis FastAPI."""
        if not FRONTEND_STUDIO_HTML.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Interface Notebook Studio introuvable.",
            )
        return FileResponse(FRONTEND_STUDIO_HTML, media_type="text/html")

    @app.get("/health", response_model=HealthResponse, tags=["Système"])
    def health_check(svc: RAGService = Depends(get_rag_service)) -> HealthResponse:
        """Vérifie l'état de l'API, de la base vectorielle et du fournisseur IA actif."""
        return HealthResponse(**svc.get_system_health())

    @app.get(
        "/models/approaches",
        response_model=ApproachesStatusResponse,
        tags=["Système"],
    )
    def get_model_approaches(
        svc: RAGService = Depends(get_rag_service),
    ) -> ApproachesStatusResponse:
        """Retourne l'état de disponibilité des deux approches Dual-Mode (Gemini Cloud vs Local Fine-tuné Ollama)."""
        return ApproachesStatusResponse(**svc.get_approaches_status())

    # --- Documents ---

    @app.post(
        "/documents",
        response_model=DocumentUploadResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["Documents"],
        dependencies=[Depends(verify_api_key)],
    )
    async def upload_document(
        file: UploadFile = File(..., description="Support de cours au format PDF."),
        course_name: str = Form(default="Général", description="Nom du module ou de la matière."),
        title: Optional[str] = Form(default=None, description="Titre personnalisé du document."),
        svc: RAGService = Depends(get_rag_service),
    ) -> DocumentUploadResponse:
        """Importe un PDF, extrait/segmente le texte, calcule les embeddings et indexe les passages."""
        if not file or not file.filename:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Aucun fichier PDF reçu dans la requête.",
            )
        try:
            content = await file.read()
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Impossible de lire le flux du fichier téléversé : {exc}",
            ) from exc

        try:
            doc = svc.ingest_pdf_bytes(
                filename=file.filename,
                content=content,
                course_name=course_name,
                title=title,
            )
        except DuplicateDocumentError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        except (ValueError, PDFExtractionError) as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Échec inattendu lors de l'indexation du PDF %s", file.filename)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Échec de l'indexation du PDF « {file.filename} » : {exc}",
            ) from exc

        return DocumentUploadResponse(
            message=f"Support « {doc['title']} » indexé avec succès ({doc['chunk_count']} passages).",
            document=DocumentMetadata(**doc),
        )

    @app.post(
        "/documents/load-samples",
        response_model=LoadSamplesResponse,
        tags=["Documents"],
        dependencies=[Depends(verify_api_key)],
    )
    def load_sample_documents(
        svc: RAGService = Depends(get_rag_service),
    ) -> LoadSamplesResponse:
        """Indexe en un clic les supports de cours de démonstration depuis data/sample_courses/."""
        try:
            result = svc.load_sample_courses()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Erreur lors du chargement des cours de démonstration")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Impossible de charger les cours de démonstration : {exc}",
            ) from exc

        return LoadSamplesResponse(
            message=result["message"],
            loaded_count=result["loaded_count"],
            skipped_count=result["skipped_count"],
            loaded_documents=[DocumentMetadata(**doc) for doc in result["loaded_documents"]],
            skipped_filenames=result["skipped_filenames"],
        )

    @app.get(
        "/documents",
        response_model=list[DocumentMetadata],
        tags=["Documents"],
        dependencies=[Depends(verify_api_key)],
    )
    def list_documents(svc: RAGService = Depends(get_rag_service)) -> list[DocumentMetadata]:
        """Liste tous les supports de cours indexés."""
        return [DocumentMetadata(**doc) for doc in svc.list_documents()]

    @app.get(
        "/documents/{document_id}",
        response_model=DocumentDetailResponse,
        tags=["Documents"],
        dependencies=[Depends(verify_api_key)],
    )
    def get_document(
        document_id: str, svc: RAGService = Depends(get_rag_service)
    ) -> DocumentDetailResponse:
        """Retourne les métadonnées d'un document et un aperçu de ses passages indexés."""
        try:
            detail = svc.get_document_detail(document_id)
        except DocumentNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        return DocumentDetailResponse(
            document=DocumentMetadata(**detail["document"]),
            preview_chunks=detail["preview_chunks"],
        )

    @app.post(
        "/documents/{document_id}/reindex",
        response_model=DocumentUploadResponse,
        tags=["Documents"],
        dependencies=[Depends(verify_api_key)],
    )
    def reindex_document(
        document_id: str, svc: RAGService = Depends(get_rag_service)
    ) -> DocumentUploadResponse:
        """Ré-extrait (avec Vision OCR) et ré-indexe un document PDF déjà présent en un clic."""
        try:
            result = svc.reindex_document(document_id)
        except DocumentNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except (FileNotFoundError, ValueError, PDFExtractionError) as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Échec inattendu lors de la ré-indexation du document %s", document_id)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Échec de la ré-indexation Vision OCR : {exc}",
            ) from exc

        doc = result["document"]
        ocr_pages = result["ocr_pages"]
        ocr_note = f", dont {ocr_pages} page(s) analysée(s) par Vision OCR" if ocr_pages else ""
        return DocumentUploadResponse(
            message=f"Support « {doc['title']} » ré-indexé ({doc['chunk_count']} passages{ocr_note}).",
            document=DocumentMetadata(**doc),
        )

    @app.delete(
        "/documents/{document_id}",
        response_model=DeleteDocumentResponse,
        tags=["Documents"],
        dependencies=[Depends(verify_api_key)],
    )
    def delete_document(
        document_id: str, svc: RAGService = Depends(get_rag_service)
    ) -> DeleteDocumentResponse:
        """Supprime un document de SQLite, de ChromaDB et du stockage local."""
        try:
            result = svc.delete_document(document_id)
        except DocumentNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        return DeleteDocumentResponse(**result)

    # --- Assistant RAG ---

    @app.post(
        "/questions",
        response_model=QuestionResponse,
        tags=["Assistant RAG"],
        dependencies=[Depends(verify_api_key)],
    )
    def ask_question(
        payload: QuestionRequest, svc: RAGService = Depends(get_rag_service)
    ) -> QuestionResponse:
        """Répond à une question étudiante à partir des cours (ou via connaissances générales si opt-in explicite)."""
        try:
            result = svc.answer_question(
                question=payload.question,
                conversation_id=payload.conversation_id,
                document_ids=payload.document_ids,
                top_k=payload.top_k,
                allow_general_knowledge=payload.allow_general_knowledge,
                tutor_mode=payload.tutor_mode,
                llm_mode=payload.llm_mode,
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        return QuestionResponse(**result)

    @app.post(
        "/questions/general",
        response_model=QuestionResponse,
        tags=["Assistant RAG"],
        dependencies=[Depends(verify_api_key)],
    )
    def ask_question_general(
        payload: QuestionRequest, svc: RAGService = Depends(get_rag_service)
    ) -> QuestionResponse:
        """Explique une notion hors-support via le tuteur IA (opt-in explicite de l'utilisateur)."""
        try:
            result = svc.answer_question(
                question=payload.question,
                conversation_id=payload.conversation_id,
                document_ids=payload.document_ids,
                top_k=payload.top_k,
                allow_general_knowledge=True,
                tutor_mode=payload.tutor_mode,
                llm_mode=payload.llm_mode,
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        return QuestionResponse(**result)

    @app.post(
        "/quiz",
        response_model=QuizResponse,
        tags=["Assistant RAG"],
        dependencies=[Depends(verify_api_key)],
    )
    def generate_quiz(
        payload: QuizRequest, svc: RAGService = Depends(get_rag_service)
    ) -> QuizResponse:
        """Génère dynamiquement un QCM (facile/examen/difficile, LaTeX + explications) sur les PDF sélectionnés."""
        try:
            result = svc.generate_quiz(
                document_ids=payload.document_ids,
                num_questions=payload.num_questions,
                difficulty=payload.difficulty,
                llm_mode=payload.llm_mode,
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        return QuizResponse(**result)

    @app.post(
        "/flashcards",
        response_model=FlashcardsResponse,
        tags=["Assistant RAG"],
        dependencies=[Depends(verify_api_key)],
    )
    def generate_flashcards(
        payload: FlashcardsRequest, svc: RAGService = Depends(get_rag_service)
    ) -> FlashcardsResponse:
        """Génère des flashcards 3D de révision rapide depuis les PDF actifs."""
        try:
            result = svc.generate_flashcards(
                document_ids=payload.document_ids,
                num_cards=payload.num_cards,
                llm_mode=payload.llm_mode,
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        return FlashcardsResponse(**result)

    @app.post(
        "/studio/visual",
        response_model=VisualResponse,
        tags=["Assistant RAG"],
        dependencies=[Depends(verify_api_key)],
    )
    def generate_studio_visual(
        payload: VisualRequest, svc: RAGService = Depends(get_rag_service)
    ) -> VisualResponse:
        """Génère une infographie ou un schéma via Nano Banana (Gemini Image) avec fallback Vector Canvas SVG."""
        try:
            result = svc.generate_visual(
                topic=payload.topic,
                document_ids=payload.document_ids,
                style=payload.style,
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        return VisualResponse(**result)

    @app.post(
        "/studio/generate-stage",
        response_model=GenerateStageResponse,
        tags=["Assistant RAG"],
        dependencies=[Depends(verify_api_key)],
    )
    def generate_studio_stage(
        payload: GenerateStageRequest, svc: RAGService = Depends(get_rag_service)
    ) -> GenerateStageResponse:
        """Génère une simulation 3D Three.js ou 2D adaptative, ses curseurs et ses formules pour N'IMPORTE QUEL sujet."""
        t0 = time.perf_counter()
        raw_topic = (payload.topic or "").strip()
        docs = svc.repo.list_documents()
        if payload.document_ids:
            id_set = set(payload.document_ids)
            selected_docs = [d for d in docs if d["id"] in id_set]
        else:
            selected_docs = docs

        topic = raw_topic
        if not topic:
            if selected_docs:
                topic = selected_docs[0].get("title") or selected_docs[0].get("filename") or "Synthèse du cours"
            else:
                topic = "Relativité Générale & Courbure de l'Espace-Temps"

        # Contexte PDF pertinent UNIQUEMENT si les passages correspondent réellement au sujet (zéro pollution)
        relevant_hits = []
        if selected_docs:
            try:
                min_th, _ = svc.effective_thresholds()
                hits = svc._hybrid_search(
                    query_text=topic,
                    expansions=[],
                    top_k=4,
                    document_ids=payload.document_ids,
                )
                relevant_hits = [h for h in hits if h.similarity_score >= min_th]
            except Exception as exc:
                logger.warning("Recherche contexte /studio/generate-stage ignorée : %s", exc)

        provider_name = svc.llm.name
        try:
            stage = svc.llm.generate_stage(topic=topic, contexts=relevant_hits, mode=payload.mode)
        except Exception as exc:
            logger.warning("Fallback generate_stage (%s) : %s", topic, exc)
            stage = ExtractiveGroundedLLMProvider().generate_stage(
                topic=topic, contexts=relevant_hits, mode=payload.mode
            )
            provider_name = "extractive-fallback"

        source_titles = list(dict.fromkeys(h.document_title for h in relevant_hits))
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        return GenerateStageResponse(
            topic=stage.get("topic") or topic,
            title=stage.get("title") or topic,
            subject_domain=stage.get("subject_domain") or "Sciences",
            render_mode=stage.get("render_mode") or ("2d" if payload.mode == "2d" else "3d"),
            description=stage.get("description") or "",
            formulas=stage.get("formulas") or [],
            controls=stage.get("controls") or [],
            scene_code=stage.get("scene_code") or "",
            source_titles=source_titles,
            llm_provider=provider_name,
            latency_ms=latency_ms,
        )

    @app.post(
        "/studio/formulas",
        response_model=AdaptiveFormulasResponse,
        tags=["Assistant RAG"],
        dependencies=[Depends(verify_api_key)],
    )
    def generate_studio_formulas(
        payload: AdaptiveFormulasRequest, svc: RAGService = Depends(get_rag_service)
    ) -> AdaptiveFormulasResponse:
        """Extrait/génère des formules 100% adaptées au PDF actif OU au sujet exact (anatomie + SVG custom)."""
        t0 = time.perf_counter()
        topic = (payload.topic or "").strip() or None
        docs = svc.repo.list_documents()
        if payload.document_ids:
            id_set = set(payload.document_ids)
            docs = [d for d in docs if d["id"] in id_set]

        selected_chunks = []
        if topic:
            if docs:
                try:
                    min_th, _ = svc.effective_thresholds()
                    hits = svc._hybrid_search(
                        query_text=topic,
                        expansions=[],
                        top_k=6,
                        document_ids=payload.document_ids,
                    )
                    selected_chunks = [h for h in hits if h.similarity_score >= min_th]
                except Exception as exc:
                    logger.warning("Recherche /studio/formulas par sujet ignorée : %s", exc)
        else:
            if not docs:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Importez au moins un support PDF ou saisissez un sujet pour générer les formules.",
                )
            from src.ai.llm import RetrievedChunk

            for doc in docs[:4]:
                doc_chunks = svc.vector_store.get_document_chunks(doc["id"])
                scored = sorted(
                    doc_chunks,
                    key=lambda c: (
                        sum(
                            1
                            for tok in ("=", "\\", "$", "∑", "∫", "β", "σ", "α", "ln", "exp", "cos", "recall", "formule", "équation", "théorème")
                            if tok in (c.get("text") or "").lower()
                        ),
                        len(c.get("text") or ""),
                    ),
                    reverse=True,
                )
                for c in scored[:3]:
                    selected_chunks.append(
                        RetrievedChunk(
                            chunk_id=c["chunk_id"],
                            document_id=doc["id"],
                            document_title=doc["title"],
                            course_name=doc["course_name"],
                            page_number=int(c["page_number"]),
                            chunk_index=int(c["chunk_index"]),
                            text=c.get("text", ""),
                            similarity_score=0.9,
                            ocr_used=bool(c.get("ocr_used", False)),
                        )
                    )

        provider_name = svc.llm.name
        try:
            formulas = svc.llm.generate_formulas(selected_chunks, topic=topic)
        except Exception as exc:
            logger.warning("Fallback /studio/formulas : %s", exc)
            formulas = ExtractiveGroundedLLMProvider().generate_formulas(selected_chunks, topic=topic)
            provider_name = "extractive-fallback"

        source_titles = list(dict.fromkeys(c.document_title for c in selected_chunks))
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        return AdaptiveFormulasResponse(
            formulas=[AdaptiveFormulaItem(**f) for f in formulas],
            topic=topic,
            source_titles=source_titles,
            llm_provider=provider_name,
            latency_ms=latency_ms,
        )

    @app.post(
        "/studio/mindmap",
        response_model=MindmapResponse,
        tags=["Assistant RAG"],
        dependencies=[Depends(verify_api_key)],
    )
    def generate_studio_mindmap(
        payload: MindmapRequest, svc: RAGService = Depends(get_rag_service)
    ) -> MindmapResponse:
        """Génère un graphe de connaissances interactif (nœuds, formules, arêtes prérequis) depuis les PDF."""
        try:
            result = svc.generate_mindmap(document_ids=payload.document_ids)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        return MindmapResponse(**result)

    @app.post(
        "/studio/audio-script",
        response_model=AudioScriptResponse,
        tags=["Assistant RAG"],
        dependencies=[Depends(verify_api_key)],
    )
    def generate_studio_audio_script(
        payload: AudioScriptRequest, svc: RAGService = Depends(get_rag_service)
    ) -> AudioScriptResponse:
        """Génère un script de podcast pédagogique IA à deux animateurs (Host A & Host B)."""
        try:
            result = svc.generate_audio_script(
                document_ids=payload.document_ids, language=payload.language
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        return AudioScriptResponse(**result)

    @app.post(
        "/studio/vector-space",
        response_model=VectorSpaceResponse,
        tags=["Assistant RAG"],
        dependencies=[Depends(verify_api_key)],
    )
    def get_studio_vector_space(
        payload: VectorSpaceRequest, svc: RAGService = Depends(get_rag_service)
    ) -> VectorSpaceResponse:
        """Projette les embeddings des passages (+ requête live) en 3D pour le Labo WebGL Three.js."""
        try:
            result = svc.get_vector_space_3d(
                document_ids=payload.document_ids,
                query=payload.query,
                max_points=payload.max_points,
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        return VectorSpaceResponse(**result)

    @app.post(
        "/studio/live-lesson",
        response_model=LiveLessonResponse,
        tags=["Assistant RAG"],
        dependencies=[Depends(verify_api_key)],
    )
    def generate_studio_live_lesson(
        payload: LiveLessonRequest, svc: RAGService = Depends(get_rag_service)
    ) -> LiveLessonResponse:
        """Génère une leçon interactive multi-scènes (narration + simulations 60fps / courbes / timelines) sur n'importe quel sujet."""
        try:
            result = svc.generate_live_lesson(
                prompt=payload.prompt,
                conversation_history=payload.conversation_history,
                document_ids=payload.document_ids,
                allow_general_knowledge=payload.allow_general_knowledge,
                language=payload.language,
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        return LiveLessonResponse(**result)

    @app.post(
        "/studio/tts",
        tags=["Assistant RAG"],
        dependencies=[Depends(verify_api_key)],
    )
    async def synthesize_studio_tts(payload: TTSRequest) -> Response:
        """Synthétise une voix neurale chaleureuse (MP3) via edge-tts après nettoyage Markdown/LaTeX."""
        spoken = clean_text_for_speech(payload.text, lang=payload.lang)
        if not spoken:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Le texte à synthétiser est vide après nettoyage.",
            )

        voice_map = {
            ("fr", "professor"): "fr-FR-HenriNeural",
            ("fr", "host_a"): "fr-FR-HenriNeural",
            ("fr", "host_b"): "fr-FR-DeniseNeural",
            ("en", "professor"): "en-US-AndrewMultilingualNeural",
            ("en", "host_a"): "en-US-AndrewMultilingualNeural",
            ("en", "host_b"): "en-US-AvaMultilingualNeural",
        }
        voice = voice_map.get((payload.lang, payload.voice_role), "fr-FR-HenriNeural")
        rate_pct = int(round((payload.rate - 1.0) * 100))
        rate_str = f"{rate_pct:+d}%"

        try:
            import edge_tts

            communicate = edge_tts.Communicate(spoken, voice=voice, rate=rate_str)
            audio_parts: list[bytes] = []
            async for chunk in communicate.stream():
                if chunk.get("type") == "audio" and chunk.get("data"):
                    audio_parts.append(chunk["data"])
            audio_bytes = b"".join(audio_parts)
            if not audio_bytes:
                raise RuntimeError("Flux audio neural vide retourné par edge-tts.")
            return Response(
                content=audio_bytes,
                media_type="audio/mpeg",
                headers={
                    "X-TTS-Voice": voice,
                    "Cache-Control": "no-store",
                },
            )
        except HTTPException:
            raise
        except Exception as exc:
            logger.warning("Synthèse neurale edge-tts indisponible (%s) : %s", voice, exc)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Synthèse neurale indisponible : {exc}",
            ) from exc

    @app.post(
        "/summaries",
        response_model=SummaryResponse,
        tags=["Assistant RAG"],
        dependencies=[Depends(verify_api_key)],
    )
    def summarize_course(
        payload: SummaryRequest, svc: RAGService = Depends(get_rag_service)
    ) -> SummaryResponse:
        """Génère un résumé structuré et les notions clés d'un support de cours indexé."""
        try:
            result = svc.summarize_document(
                document_id=payload.document_id,
                detail_level=payload.detail_level,
                llm_mode=payload.llm_mode,
            )
        except DocumentNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        return SummaryResponse(**result)

    @app.post(
        "/recommendations",
        response_model=RecommendationResponse,
        tags=["Assistant RAG"],
        dependencies=[Depends(verify_api_key)],
    )
    def recommend_resources(
        payload: RecommendationRequest, svc: RAGService = Depends(get_rag_service)
    ) -> RecommendationResponse:
        """Recommande les passages et supports de cours les plus pertinents pour réviser une notion."""
        try:
            result = svc.recommend_resources(topic=payload.topic, top_k=payload.top_k)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        return RecommendationResponse(**result)

    # --- Historique & Feedback ---

    @app.get(
        "/history/conversations",
        response_model=list[ConversationSummary],
        tags=["Historique"],
        dependencies=[Depends(verify_api_key)],
    )
    def list_conversations(
        limit: int = 50, svc: RAGService = Depends(get_rag_service)
    ) -> list[ConversationSummary]:
        """Retourne l'historique des conversations de l'étudiant."""
        return [ConversationSummary(**c) for c in svc.repo.list_conversations(limit=limit)]

    @app.get(
        "/history/conversations/{conversation_id}",
        response_model=ConversationDetailResponse,
        tags=["Historique"],
        dependencies=[Depends(verify_api_key)],
    )
    def get_conversation_detail(
        conversation_id: str, svc: RAGService = Depends(get_rag_service)
    ) -> ConversationDetailResponse:
        """Récupère l'ensemble des échanges d'une conversation."""
        conv = svc.repo.get_conversation(conversation_id)
        if not conv:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Conversation introuvable : {conversation_id}",
            )
        messages = svc.repo.get_messages(conversation_id)
        return ConversationDetailResponse(
            conversation=ConversationSummary(**conv),
            messages=messages,
        )

    @app.delete(
        "/history/conversations/{conversation_id}",
        status_code=status.HTTP_204_NO_CONTENT,
        tags=["Historique"],
        dependencies=[Depends(verify_api_key)],
    )
    def delete_conversation(
        conversation_id: str, svc: RAGService = Depends(get_rag_service)
    ) -> None:
        """Supprime une conversation et tous ses messages associés."""
        deleted = svc.repo.delete_conversation(conversation_id)
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Conversation introuvable : {conversation_id}",
            )

    @app.post(
        "/history/messages/{message_id}/feedback",
        response_model=FeedbackResponse,
        tags=["Historique"],
        dependencies=[Depends(verify_api_key)],
    )
    def submit_feedback(
        message_id: str,
        payload: FeedbackRequest,
        svc: RAGService = Depends(get_rag_service),
    ) -> FeedbackResponse:
        """Enregistre le retour qualité d'un étudiant sur une réponse de l'assistant."""
        fb = svc.repo.add_feedback(
            message_id=message_id, rating=payload.rating, comment=payload.comment
        )
        if not fb:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Message introuvable : {message_id}",
            )
        return FeedbackResponse(
            message="Merci pour votre retour pédagogique !",
            message_id=message_id,
            rating=payload.rating,
        )

    return app


app = create_app()
