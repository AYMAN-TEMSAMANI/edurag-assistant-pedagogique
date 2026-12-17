# 🎓 EduRAG — Assistant Pédagogique Intelligent (Projet 01)

**Module** : Développement d'Applications Intelligentes (Cycle Ingénieur)  
**Stack** : Python 3.11 · FastAPI · Streamlit · ChromaDB · SQLite · LLM (Groq/OpenAI, Gemini, Ollama ou mode extractif hors-ligne) · Docker

Plateforme interactive permettant aux étudiants d'interroger leurs supports de cours PDF et d'obtenir des **réponses sourcées** avec **détection d'incertitude**, des **résumés structurés**, des **recommandations de ressources** et un **historique complet des échanges**.

## Alignement avec les 6 chapitres du programme

| Chapitre | Implémentation & Preuve dans le dépôt |
| --- | --- |
| **Ch. 1 — Cadrage** | `docs/01_cahier_des_charges.md` (problématique, utilisateurs, cas d'usage, critères mesurables, limites & éthique) |
| **Ch. 2 — Conception** | `docs/02_architecture_et_uml.md` (architecture 4 couches + diagrammes UML Use Case, Classes et Séquence) |
| **Ch. 3 — Module IA & Évaluation** | `src/ai/` (PDF, chunking, embeddings, ChromaDB, LLM) + `evaluation/eval_rag.py` + `docs/03_evaluation_rag.md` |
| **Ch. 4 — API REST & Tests** | `src/api/main.py` (FastAPI + Swagger `/docs` + `X-API-Key`) + `tests/` (10 tests unitaires & intégration API) |
| **Ch. 5 — Interface interactive** | `frontend/app.py` (Streamlit 5 vues : Chat RAG, Bibliothèque PDF, Résumés, Recommandations, Historique) |
| **Ch. 6 — Packaging & Démo** | Git avec historique, `requirements.txt`, `.env.example`, `models/model_manifest.json`, `Dockerfile.*`, `docker-compose.yml`, `docs/04_guide_demonstration.md` |

## Structure du projet

```text
assistant_pedagogique_rag/
├── src/
│   ├── config.py                # Configuration centralisée (.env)
│   ├── models/schemas.py        # Validation Pydantic v2 (requêtes & réponses)
│   ├── data/database.py         # Persistance SQLite (documents, historique, feedbacks)
│   ├── ai/
│   │   ├── pdf_parser.py        # Extraction & nettoyage PDF
│   │   ├── chunker.py           # Découpage sémantique avec recouvrement
│   │   ├── embeddings.py        # SentenceTransformers / OpenAI / Ollama / Fallback
│   │   ├── vector_store.py      # ChromaDB persistant (cosinus) + Fallback local
│   │   └── llm.py               # Groq-OpenAI / Gemini / Ollama / Extractif sourcé
│   ├── services/rag_service.py  # Logique métier & calcul de confiance
│   └── api/
│       ├── dependencies.py      # Injection de dépendances & sécurité X-API-Key
│       └── main.py              # Endpoints REST FastAPI & Swagger
├── frontend/app.py              # Interface utilisateur Streamlit
├── evaluation/                  # Dataset, script d'évaluation, rapports & graphiques
├── tests/                       # Tests unitaires et tests d'intégration API
├── scripts/                     # Générateur de 3 supports de cours PDF de démo
├── docs/                        # Documentation complète alignée sur les 6 chapitres
├── models/model_manifest.json   # Versionnement des modèles et hyperparamètres
├── Dockerfile.api
├── Dockerfile.frontend
└── docker-compose.yml
```

## Démarrage rapide (Local)

```bash
# 1. Créer un environnement virtuel et installer les dépendances
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt

# 2. Configurer les variables d'environnement (optionnel : fonctionne aussi hors-ligne)
cp .env.example .env

# 3. Lancer l'API FastAPI (Swagger disponible sur http://localhost:8000/docs)
uvicorn src.api.main:app --reload --port 8000

# 4. Dans un second terminal, lancer l'interface Streamlit (http://localhost:8501)
streamlit run frontend/app.py
```

## Démarrage rapide (Docker)

```bash
docker compose up --build
```
- **API & Swagger UI** : `http://localhost:8000/docs`
- **Interface Streamlit** : `http://localhost:8501`

## Endpoints REST principaux

| Méthode | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | État du système, vector store et fournisseur IA actif |
| `POST` | `/documents` | Importer et indexer un support PDF (anti-doublon SHA-256) |
| `GET` | `/documents` | Lister les supports indexés |
| `GET` | `/documents/{id}` | Détails et aperçu des chunks d'un support |
| `DELETE` | `/documents/{id}` | Supprimer un support (SQLite + ChromaDB + fichier) |
| `POST` | `/questions` | Poser une question RAG sourcée avec niveau de confiance |
| `POST` | `/summaries` | Générer un résumé structuré (`short`, `medium`, `detailed`) |
| `POST` | `/recommendations` | Recommander les passages pertinents sur une notion |
| `GET` | `/history/conversations` | Lister l'historique des échanges |
| `GET` / `DELETE` | `/history/conversations/{id}` | Consulter ou supprimer une conversation |
| `POST` | `/history/messages/{id}/feedback` | Enregistrer un retour étudiant (`+1` / `-1`) |

## Tests automatisés & Évaluation RAG

```bash
# Exécuter l'ensemble des tests unitaires et API (10/10)
python -m unittest discover -s tests -v

# Exécuter le benchmark d'évaluation RAG (génère eval_report.md et eval_charts.png)
python evaluation/eval_rag.py
```
