"""Application FastAPI exposant les services intelligents de l'assistant pédagogique RAG."""

from __future__ import annotations

import logging
import time
from typing import Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from src.ai.pdf_parser import PDFExtractionError
from src.api.dependencies import get_rag_service, verify_api_key
from src.config import BASE_DIR, Settings, get_settings
from src.models.schemas import (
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
    HealthResponse,
    LoadSamplesResponse,
    QuestionRequest,
    QuestionResponse,
    QuizRequest,
    QuizResponse,
    RecommendationRequest,
    RecommendationResponse,
    SummaryRequest,
    SummaryResponse,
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
        "/studio/formulas",
        response_model=FormulasResponse,
        tags=["Assistant RAG"],
        dependencies=[Depends(verify_api_key)],
    )
    def generate_studio_formulas(
        payload: FormulasRequest, svc: RAGService = Depends(get_rag_service)
    ) -> FormulasResponse:
        """Extrait les formules mathématiques clés des PDF avec anatomie colorée des paramètres et dessin live."""
        try:
            result = svc.generate_formulas(document_ids=payload.document_ids)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        return FormulasResponse(**result)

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
                document_id=payload.document_id, detail_level=payload.detail_level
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
