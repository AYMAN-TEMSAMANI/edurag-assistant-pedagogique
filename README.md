# 🎓 EduRAG — Assistant Pédagogique Intelligent & AI Learning Studio

[![EduRAG CI](https://github.com/AYMAN-TEMSAMANI/edurag-assistant-pedagogique/actions/workflows/ci.yml/badge.svg)](https://github.com/AYMAN-TEMSAMANI/edurag-assistant-pedagogique/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-FF6F00)
![Docker](https://img.shields.io/badge/Docker-Compose%20Ready-2496ED?logo=docker&logoColor=white)

> **Projet 01 — Cycle Ingénieur**  
> **Équipe** : **TEMSAMANI Ayman** & **ZITI Rabab** — **EMSI Tanger**  
> **Module** : *Développement d'Applications Intelligentes*

**EduRAG** est une plateforme d'étude IA multimodale conçue comme un studio **Apple + NotebookLM + Desmos + Nano Banana** : elle permet aux étudiants d'interroger n'importe quel support de cours PDF (texte natif, diapositives screenshots, tableaux, équations mathématiques ou scans) avec **ancrage strict anti-hallucination (Ch. 3)**, **citations page par page**, **dessin mathématique interactif 60fps**, **flashcards 3D niveau examen** et **génération d'infographies IA**.

---

## ✨ Fonctionnalités Phares

- **👁️ Multimodal Vision OCR Universel (`pypdf` + `pypdfium2` + Gemini Vision)** : détecte automatiquement les diapositives contenant des captures d'écran, tableaux ou formules en images, les transcrit en parallèle en Markdown + LaTeX (`$$...$$` / `$...$`), marque les passages `Vision OCR` et propose un bouton de ré-indexation 1-clic (`↻`) par document.
- **🛡️ Ancrage 3 Niveaux & Tuteur Hors-Support Opt-In (100 % Conforme Ch. 3)** :
  1. **Dans le cours** : réponse sourcée de niveau professeur avec formules KaTeX, courbe interactive et citations cliquables `[1]`.
  2. **Partiellement couvert** : répond sur la partie présente dans les PDF et propose **`✨ Compléter la partie hors-cours (IA Générale)`**.
  3. **Hors-cours (`allow_general_knowledge=False` par défaut)** : refus prudent (`uncertainty_flag=True`, zéro hallucination) accompagné du bouton opt-in **`✨ Expliquer quand même en détail`**, clairement tagué **`🌐 Hors-support · Connaissances générales IA`**.
- **🧠 Recherche Hybride, Acronymes & Mémoire 6 Tours** : combine similarité cosinus dense (`paraphrase-multilingual-MiniLM-L12-v2`), boost lexical/abréviations (`reg log`, `reg lin`, `cv`, `ml`, `ia`, `bd`, `svm`, `acp`…), pénalité anti-diapos intercalaires vides et mémoire SQLite des 6 derniers tours.
- **📈 Labo Courbes & Maths 60fps** : graphes interactifs HTML5 Canvas 2D (Sigmoïde, Log-Loss, Descente de Gradient, Régression Linéaire, Distribution Normale, ReLU) avec sliders en temps réel, survol `(x, y)` et animations fluides directement dans le chat et le Studio.
- **∑ Formulaire Interactif (Anatomie des Formules & Dessin Live)** : extrait automatiquement les équations des PDF, affiche une puce colorée interactive pour chaque symbole ($\beta_0$, $\beta_1$, $P$, $\alpha$, $y_i$…), explique son rôle et son effet visuel, et anime la courbe/diagramme en direct.
- **🃏 Study Deck · Flashcards 3D Examen** : génère 8 cartes d'entraînement approfondies (pièges d'examen, dérivations LaTeX, comparaisons, applications) avec retournement 3D 60fps, bouton **Indice**, auto-évaluation (`À revoir` / `Moyen` / `Maîtrisé`), barre de maîtrise et raccourcis clavier (`Espace`, `←`/`→`, `H`, `1`/`2`/`3`).
- **🎓 Quiz Exam IA Dynamique** : génère 5 QCM personnalisés selon 3 niveaux (*Facile / Examen / Difficile*) avec formules KaTeX, explications sourcées, anneau de score animé et confettis à 100 %.
- **🎨 Canvas Visuel · Nano Banana** : génère des infographies, schémas d'architecture, mindmaps ou fiches formules via Gemini Native Image (`Nano Banana`) avec bascule garantie vers un **Vector Canvas SVG** dark-mode et export **PNG haute résolution** en 1 clic.
- **🖥️ Studio 3 Colonnes Redimensionnable & Réorganisable (60fps)** : poignées de redimensionnement fluides, glisser-déposer / flèches `←`/`→` pour réorganiser **Sources / Chat / Studio**, palette **Spotlight (`Ctrl+K`)**, **Trace RAG** dépliable sous chaque réponse et tiroir **Inspecteur de Source**.

---

## 📋 Alignement avec les 6 chapitres du Cahier des Charges

| Chapitre | Implémentation & Preuve dans le dépôt |
| --- | --- |
| **Ch. 1 — Cadrage & Éthique** | `docs/01_cahier_des_charges.md` (problématique, personas, cas d'usage, critères mesurables, garde-fous éthiques) |
| **Ch. 2 — Conception & UML** | `docs/02_architecture_et_uml.md` (architecture 4 couches + diagrammes UML Use Case, Classes et Séquence) |
| **Ch. 3 — Module IA & Évaluation** | `src/ai/` (Vision OCR, chunking, embeddings, ChromaDB, LLM hybride) + `evaluation/eval_rag.py` + `docs/03_evaluation_rag.md` |
| **Ch. 4 — API REST & Tests** | `src/api/main.py` (FastAPI + Swagger `/docs` + `X-API-Key`) + `tests/` (**13 tests unitaires & intégration API**) |
| **Ch. 5 — Interfaces Interactives** | `frontend/edurag_notebook_studio.html` (Notebook Studio 60fps servi sur `/`) + `frontend/app.py` (Streamlit) |
| **Ch. 6 — Packaging, Docker & CI/CD** | Git workflow, `.github/workflows/ci.yml`, `requirements.txt`, `.env.example`, `models/model_manifest.json`, `Dockerfile.*`, `docker-compose.yml` |

---

## 🗂️ Structure du projet

```text
assistant_pedagogique_rag/
├── .github/workflows/ci.yml              # Pipeline CI/CD GitHub Actions (unit-tests + docker-build)
├── src/
│   ├── config.py                         # Configuration centralisée (.env)
│   ├── models/schemas.py                 # Schémas Pydantic v2 (RAG, Opt-in, Quiz, Flashcards, Formules, Visuels)
│   ├── data/database.py                  # Persistance SQLite (documents, SHA-256, conversations, feedbacks)
│   ├── ai/
│   │   ├── pdf_parser.py                 # Extraction pypdf + Gemini Vision OCR parallèle (pypdfium2)
│   │   ├── chunker.py                    # Chunking sémantique préservant tableaux Markdown & équations $$...$$
│   │   ├── embeddings.py                 # SentenceTransformers multilingue / OpenAI / Ollama / TF-IDF
│   │   ├── vector_store.py               # ChromaDB persistant (cosinus) + LocalVectorStore
│   │   └── llm.py                        # Gemini (+ Nano Banana Image) / OpenAI-Groq / Ollama / Extractif
│   ├── services/rag_service.py           # Orchestration hybride, mémoire 6 tours, 3-tier grounding & outils Studio
│   └── api/
│       ├── dependencies.py               # Injection de dépendances & sécurité X-API-Key
│       └── main.py                       # Endpoints REST FastAPI + service Notebook Studio (/)
├── frontend/
│   ├── edurag_notebook_studio.html       # Notebook Studio 60fps (KaTeX, Canvas 2D, Flashcards 3D, Nano Banana)
│   └── app.py                            # Interface alternative Streamlit
├── evaluation/                           # Dataset, script de benchmark RAG, rapports & graphiques
├── tests/                                # 13 tests unitaires et d'intégration FastAPI
├── scripts/                              # Générateur des 3 supports PDF de démonstration
├── docs/                                 # Documentation complète des 6 chapitres
├── models/model_manifest.json            # Versionnement des modèles & hyperparamètres
├── Dockerfile.api                        # Image FastAPI + Notebook Studio (port 8000)
├── Dockerfile.frontend                   # Image Streamlit (port 8501)
└── docker-compose.yml                    # Orchestration complète avec healthcheck & volume persistant
```

---

## 🚀 Démarrage rapide (Local)

```bash
# 1. Créer un environnement virtuel Python 3.11 et installer les dépendances
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell : .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Configurer les variables d'environnement (ex: GEMINI_API_KEY)
cp .env.example .env

# 3. Lancer FastAPI + Notebook Studio (port 8000)
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Accès immédiat :
- **EduRAG Notebook Studio (UI flagship)** : `http://127.0.0.1:8000/`
- **Documentation Swagger Interactive** : `http://127.0.0.1:8000/docs`
- *(Optionnel)* Interface Streamlit : `streamlit run frontend/app.py` (`http://localhost:8501`)

---

## 🐳 Démarrage rapide (Docker)

```bash
# Lancer toute la stack (API + Notebook Studio + Streamlit) avec persistance des données
docker compose up --build
```

Ou uniquement le conteneur **API + Notebook Studio** :

```bash
docker build -f Dockerfile.api -t edurag-api .
docker run -p 8000:8000 --env-file .env edurag-api
```

- **Notebook Studio & API** : `http://localhost:8000/`
- **Swagger UI** : `http://localhost:8000/docs`
- **Healthcheck** : `http://localhost:8000/health`
- **Interface Streamlit** : `http://localhost:8501`

---

## 🔌 Endpoints REST principaux

| Méthode | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Sert l'interface web **EduRAG Notebook Studio** |
| `GET` | `/health` | État du système, vector store, embeddings et LLM actif |
| `POST` | `/documents` | Importer et indexer un PDF (Vision OCR + anti-doublon SHA-256) |
| `POST` | `/documents/load-samples` | Indexer en 1 clic les 3 supports de cours de démonstration |
| `GET` | `/documents` / `/documents/{id}` | Lister les supports ou inspecter leurs passages indexés |
| `POST` | `/documents/{id}/reindex` | Ré-analyser un PDF existant avec **Gemini Vision OCR** |
| `DELETE` | `/documents/{id}` | Supprimer un support (SQLite + ChromaDB + fichier) |
| `POST` | `/questions` | Question RAG hybride (`allow_general_knowledge=false` par défaut) |
| `POST` | `/questions/general` | Explication hors-support opt-in par le Tuteur IA Général |
| `POST` | `/summaries` | Fiche de révision structurée (`short`, `medium`, `detailed`) |
| `POST` | `/recommendations` | Radar sémantique des pages et passages à réviser |
| `POST` | `/quiz` | Générer 5 QCM dynamiques (`facile`, `examen`, `difficile`) |
| `POST` | `/flashcards` | Générer 8 flashcards 3D de niveau examen (LaTeX + indices) |
| `POST` | `/studio/formulas` | Extraire l'anatomie interactive des formules & courbes live |
| `POST` | `/studio/visual` | Générer une infographie **Nano Banana** (ou Vector Canvas SVG) |
| `GET` / `DELETE` | `/history/conversations[/{id}]` | Consulter ou supprimer l'historique SQLite |
| `POST` | `/history/messages/{id}/feedback` | Enregistrer un retour étudiant (`+1` / `-1`) |

---

## 🧪 Tests automatisés, CI/CD & Évaluation RAG

```bash
# Exécuter les 13 tests unitaires et API hors-ligne (identique à GitHub Actions CI)
EMBEDDING_PROVIDER=tfidf VECTOR_STORE_BACKEND=local python -m unittest discover -s tests -v

# Exécuter le benchmark d'évaluation RAG (Ch. 3)
python evaluation/eval_rag.py
```

---

## 👥 Équipe Projet

- **TEMSAMANI Ayman** — Cycle Ingénieur, **EMSI Tanger**
- **ZITI Rabab** — Cycle Ingénieur, **EMSI Tanger**
