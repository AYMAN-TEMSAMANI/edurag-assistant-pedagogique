"""Génère trois supports de cours PDF réalistes pour tester et démontrer le système RAG."""

from __future__ import annotations

from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

COURSES = [
    {
        "filename": "01_Architecture_Applications_IA.pdf",
        "title": "Chapitre 1 & 2 : Architecture des Applications Intelligentes et RAG",
        "pages": [
            [
                "1. Architecture en couches d'une application intelligente",
                (
                    "Une application intelligente de niveau ingénieur ne se limite pas à un notebook "
                    "d'entraînement. Elle doit séparer clairement quatre couches indépendantes : "
                    "la couche Interface utilisateur (Streamlit ou React), la couche Logique métier "
                    "et API REST (FastAPI), le Module IA (embeddings, modèles pré-entraînés ou LLM) "
                    "et la couche Données (base relationnelle SQLite/PostgreSQL et base vectorielle "
                    "comme ChromaDB ou FAISS). Cette séparation facilite les tests unitaires, la "
                    "maintenabilité et le remplacement d'un modèle sans réécrire l'interface."
                ),
                "2. Principe de la Génération Augmentée par Récupération (RAG)",
                (
                    "Le RAG (Retrieval-Augmented Generation) réduit les hallucinations des grands "
                    "modèles de langage en ancrant chaque réponse dans une base documentaire vérifiable. "
                    "Le pipeline comporte deux phases : une phase d'indexation hors-ligne (extraction PDF, "
                    "nettoyage, découpage en chunks avec recouvrement, calcul d'embeddings et stockage "
                    "dans ChromaDB) et une phase d'inférence en ligne (vectorisation de la question, "
                    "recherche des top-k passages par similarité cosinus et génération d'une réponse sourcée)."
                ),
            ],
            [
                "3. Stratégies de découpage (Chunking) et embeddings",
                (
                    "Un bon chunking équilibre contexte sémantique et granularité. Des chunks entre "
                    "500 et 800 caractères avec un recouvrement (overlap) de 100 à 150 caractères "
                    "évitent de couper une définition importante en plein milieu. Les embeddings "
                    "multilingues tels que paraphrase-multilingual-MiniLM-L12-v2 projettent les phrases "
                    "françaises et anglaises dans un espace vectoriel commun où la similarité cosinus "
                    "mesure la proximité sémantique."
                ),
                "4. Gestion de l'incertitude et précautions éthiques",
                (
                    "Un assistant pédagogique responsable doit détecter lorsque la similarité maximale "
                    "des passages retrouvés reste sous un seuil critique (par exemple 0.22). Dans ce cas, "
                    "le système doit signaler explicitement son incertitude et refuser d'inventer une "
                    "réponse non fondée. Les données des étudiants et les supports propriétaires doivent "
                    "respecter le droit d'auteur et la confidentialité."
                ),
            ],
        ],
    },
    {
        "filename": "02_Evaluation_ML_et_RAG.pdf",
        "title": "Chapitre 3 : Intégration et Évaluation des Modèles Intelligents",
        "pages": [
            [
                "1. Séparation des données et prévention du surapprentissage",
                (
                    "En apprentissage supervisé, le jeu de données est séparé en trois ensembles "
                    "distincts : entraînement (train, typiquement 70 %), validation (15 % pour régler "
                    "les hyperparamètres) et test (15 % pour mesurer la généralisation finale). La "
                    "validation croisée k-fold (k=5 ou k=10) réduit la variance de l'estimation sur "
                    "les petits jeux de données. Le surapprentissage (overfitting) survient lorsque le "
                    "modèle mémorise le bruit d'entraînement au détriment de ses performances en test."
                ),
                "2. Métriques classiques de classification et de régression",
                (
                    "Pour la classification binaire ou multi-classe, on évalue la précision (precision), "
                    "le rappel (recall), le score F1 (moyenne harmonique de la précision et du rappel) "
                    "et l'aire sous la courbe ROC (AUC-ROC). Pour la régression, on privilégie le RMSE "
                    "(Root Mean Squared Error), le MAE (Mean Absolute Error) et le coefficient R2."
                ),
            ],
            [
                "3. Évaluation spécifique d'un système RAG",
                (
                    "L'évaluation d'un système RAG repose sur quatre dimensions complémentaires : "
                    "1) la pertinence des passages retrouvés (Context Recall@k et précision de recherche), "
                    "2) la fidélité des réponses (Faithfulness : chaque affirmation doit être appuyée par "
                    "un passage cité), 3) le taux de détection des questions hors-corpus (refus des "
                    "réponses non fondées ou hallucinations), et 4) la latence de bout en bout (temps "
                    "moyen et 95e centile P95 en millisecondes)."
                ),
                "4. Analyse des erreurs et cas limites",
                (
                    "Les cas limites à tester systématiquement incluent les PDF scannés sans couche texte, "
                    "les questions ambiguës ou trop courtes, les requêtes totalement hors programme "
                    "(ex : recette de cuisine dans un cours d'informatique), et les documents volumineux."
                ),
            ],
        ],
    },
    {
        "filename": "03_APIs_REST_SQLite_Docker.pdf",
        "title": "Chapitres 4, 5 & 6 : APIs REST FastAPI, SQLite et Packaging Docker",
        "pages": [
            [
                "1. Conception d'APIs REST intelligentes avec FastAPI",
                (
                    "FastAPI est un framework Python asynchrone basé sur Starlette et Pydantic. Il génère "
                    "automatiquement une documentation interactive OpenAPI et Swagger UI (/docs). Une API "
                    "robuste valide strictement ses schémas d'entrée et renvoie des codes HTTP cohérents : "
                    "200 OK, 201 Created lors de l'import d'un document, 400 Bad Request pour une entrée "
                    "invalide, 401 Unauthorized si la clé API X-API-Key est refusée, 404 Not Found si la "
                    "ressource n'existe pas, 409 Conflict pour un doublon, et 422 Unprocessable Entity "
                    "pour une erreur de validation Pydantic."
                ),
                "2. Persistance hybride SQLite et ChromaDB",
                (
                    "Dans un assistant pédagogique, SQLite stocke les données structurées : catalogue "
                    "des documents, empreintes SHA-256 anti-doublon, historique des conversations, "
                    "messages et retours utilisateurs. ChromaDB stocke en parallèle les vecteurs "
                    "d'embeddings et les passages de texte pour la recherche sémantique rapide."
                ),
            ],
            [
                "3. Tests automatisés et pyramide de tests",
                (
                    "La qualité logicielle impose des tests unitaires (validation du chunker, du calcul "
                    "de confiance et du service RAG) complétés par des tests d'intégration API utilisant "
                    "TestClient. Chaque endpoint doit être vérifié sur les cas normaux, les entrées "
                    "invalides, les cas limites et les scénarios d'incertitude."
                ),
                "4. Packaging reproductible, Git et Docker",
                (
                    "Le chapitre 6 exige un dépôt Git propre avec historique de commits, un fichier "
                    "requirements.txt figé, une configuration externalisée via .env, un manifeste de "
                    "versionnement du modèle IA et une conteneurisation Docker (Dockerfile + docker-compose) "
                    "garantissant une exécution identique sur n'importe quelle machine."
                ),
            ],
        ],
    },
]


def build_sample_pdfs(output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "CourseTitle",
        parent=styles["Heading1"],
        fontSize=15,
        spaceAfter=14,
        leading=19,
    )
    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontSize=12,
        spaceBefore=10,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "CourseBody",
        parent=styles["BodyText"],
        fontSize=10.5,
        leading=15,
        spaceAfter=10,
    )

    generated: list[Path] = []
    for course in COURSES:
        pdf_path = output_dir / course["filename"]
        doc = SimpleDocTemplate(
            str(pdf_path),
            pagesize=A4,
            leftMargin=2 * cm,
            rightMargin=2 * cm,
            topMargin=2 * cm,
            bottomMargin=2 * cm,
        )
        story = [Paragraph(course["title"], title_style), Spacer(1, 6)]
        for page_idx, blocks in enumerate(course["pages"]):
            if page_idx > 0:
                story.append(PageBreak())
            for i in range(0, len(blocks), 2):
                story.append(Paragraph(blocks[i], heading_style))
                story.append(Paragraph(blocks[i + 1], body_style))
        doc.build(story)
        generated.append(pdf_path)
    return generated


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent / "data" / "sample_courses"
    paths = build_sample_pdfs(base)
    print(f"Généré {len(paths)} supports de cours PDF dans {base}")
