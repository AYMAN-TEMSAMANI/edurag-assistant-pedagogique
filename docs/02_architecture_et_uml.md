# Chapitre 2 — Conception, Architecture et Diagrammes UML

## 1. Architecture en 4 couches séparées

L'application respecte strictement la séparation des responsabilités exigée par le module :

```mermaid
flowchart TB
    subgraph UI["Couche 1 — Interface Interactive (Streamlit)"]
        ST["frontend/app.py<br/>Chat RAG · Bibliothèque PDF · Résumés · Recommandations · Historique"]
    end

    subgraph API["Couche 2 — API REST & Logique Métier (FastAPI)"]
        FAST["src/api/main.py<br/>Validation Pydantic · Auth X-API-Key · Swagger /docs"]
        SVC["src/services/rag_service.py<br/>RAGService (Orchestration, Confiance, Résumés, Recos)"]
    end

    subgraph AI["Couche 3 — Module Intelligence Artificielle"]
        PDF["src/ai/pdf_parser.py & chunker.py"]
        EMB["src/ai/embeddings.py<br/>SentenceTransformers / OpenAI / Ollama / Fallback"]
        LLM["src/ai/llm.py<br/>Groq-OpenAI / Gemini / Ollama / Extractif"]
    end

    subgraph DATA["Couche 4 — Données & Persistance"]
        CHROMA[("ChromaDB<br/>Vecteurs & Passages")]
        SQLITE[("SQLite<br/>Documents, Historique, Feedbacks")]
        FS[("Stockage Fichiers<br/>data/uploads/*.pdf")]
    end

    ST -->|HTTP/JSON & Multipart| FAST
    FAST --> SVC
    SVC --> PDF
    SVC --> EMB
    SVC --> LLM
    SVC --> CHROMA
    SVC --> SQLITE
    SVC --> FS
```

## 2. Diagramme de Cas d'Utilisation (Use Case UML)

```mermaid
flowchart LR
    Etudiant(("Étudiant"))
    Enseignant(("Enseignant"))

    subgraph System["Assistant Pédagogique Intelligent (RAG)"]
        UC1["Poser une question sourcée (RAG)"]
        UC2["Consulter les sources & score de confiance"]
        UC3["Générer un résumé de cours"]
        UC4["Obtenir des recommandations de ressources"]
        UC5["Consulter l'historique & noter une réponse"]
        UC6["Importer / Indexer un support PDF"]
        UC7["Supprimer un support de cours"]
    end

    Etudiant --> UC1
    Etudiant --> UC3
    Etudiant --> UC4
    Etudiant --> UC5
    UC1 -.->|include| UC2

    Enseignant --> UC6
    Enseignant --> UC7
    Enseignant --> UC1
```

## 3. Diagramme de Classes (UML)

```mermaid
classDiagram
    class Settings {
        +str app_name
        +Path sqlite_path
        +Path chroma_dir
        +int chunk_size
        +int chunk_overlap
        +float min_similarity_threshold
        +ensure_directories()
    }

    class RAGService {
        -Settings settings
        -SQLiteRepository repo
        -EmbeddingProvider embeddings
        -VectorStore vector_store
        -LLMProvider llm
        +ingest_pdf_bytes(filename, content, course_name) dict
        +answer_question(question, conversation_id, document_ids, top_k) dict
        +summarize_document(document_id, detail_level) dict
        +recommend_resources(topic, top_k) dict
        +delete_document(document_id) dict
    }

    class SQLiteRepository {
        -Path db_path
        +create_document(...) dict
        +list_documents() list
        +delete_document(doc_id) dict
        +create_conversation(title) dict
        +add_message(...) dict
        +add_feedback(message_id, rating, comment) dict
    }

    class EmbeddingProvider {
        <<interface>>
        +str name
        +embed_texts(texts) list
        +embed_query(query) list
    }

    class VectorStore {
        <<interface>>
        +str backend_name
        +add_chunks(chunks, embeddings) int
        +search(query_embedding, top_k, document_ids) list
        +delete_document(document_id) int
    }

    class LLMProvider {
        <<interface>>
        +str name
        +generate_rag_answer(question, contexts) str
        +generate_summary(title, full_text, detail_level) str
    }

    RAGService --> Settings
    RAGService --> SQLiteRepository
    RAGService --> EmbeddingProvider
    RAGService --> VectorStore
    RAGService --> LLMProvider
```

## 4. Diagramme de Séquence — Question-Réponse RAG avec Gestion d'Incertitude

```mermaid
sequenceDiagram
    actor Etudiant
    participant UI as Streamlit UI
    participant API as FastAPI (/questions)
    participant SVC as RAGService
    participant DB as SQLite
    participant VS as ChromaDB
    participant LLM as LLMProvider

    Etudiant->>UI: Saisit une question
    UI->>API: POST /questions (JSON)
    API->>SVC: answer_question(question, conv_id, top_k)
    SVC->>DB: Enregistre le message utilisateur
    SVC->>SVC: Vectorise la question (EmbeddingProvider)
    SVC->>VS: search(query_vec, top_k, document_ids)
    VS-->>SVC: Top-k passages + scores de similarité
    SVC->>SVC: _compute_confidence(passages)

    alt Score < seuil d'incertitude (Hors-corpus)
        SVC-->>SVC: Génère message de refus prudent + uncertainty_warning
    else Score >= seuil
        SVC->>LLM: generate_rag_answer(question, passages)
        LLM-->>SVC: Réponse structurée avec citations [Cours, p. X]
    end

    SVC->>DB: Sauvegarde la réponse, sources, confiance et latence
    SVC-->>API: QuestionResponse
    API-->>UI: 200 OK (JSON + X-Process-Time-Ms)
    UI-->>Etudiant: Affiche réponse, badge de confiance et sources dépliables
```
