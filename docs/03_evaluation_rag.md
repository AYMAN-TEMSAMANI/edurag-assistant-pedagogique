# Chapitre 3 — Intégration du Modèle IA et Évaluation RAG

## 1. Pipeline IA intégré
- **Extraction & prétraitement** : `pypdf` extrait le texte page par page ; `clean_extracted_text` supprime les césures cassées (`archi-\ntecture`) et normalise les sauts de ligne.
- **Chunking sémantique** : découpage respectant les limites de phrases/paragraphes (`chunk_size = 700` caractères, `chunk_overlap = 120` caractères) afin de préserver la continuité des définitions.
- **Embeddings modulaires** :
  - Production multilingue : `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (ou OpenAI / Ollama `nomic-embed-text`).
  - Mode CI / hors-ligne léger : `hashing_hybrid_2048d` (n-grammes mots + caractères avec `alternate_sign=True`).
- **Base vectorielle** : **ChromaDB** persistant (distance cosinus `hnsw:space: cosine`), avec fallback `LocalVectorStore` pour environnements minimalistes.
- **Génération LLM** : architecture ouverte supportant **Groq / OpenAI**, **Google Gemini**, **Ollama local** et un **synthétiseur extractif 100 % sourcé** hors-ligne.

## 2. Protocole d'évaluation
Le script reproductible `evaluation/eval_rag.py` évalue le pipeline sur **3 supports de cours PDF** (`data/sample_courses/`) et un jeu de **12 questions étiquetées** (`evaluation/eval_dataset.json`) :
- **9 questions dans le corpus** couvrant l'architecture IA, le RAG, le chunking, l'évaluation ML/RAG, FastAPI, SQLite et Docker.
- **3 questions hors-corpus** (cuisine, football, astronomie) testant la capacité à **refuser d'halluciner**.

## 3. Résultats mesurés (exécution vérifiée)
Les résultats complets sont enregistrés dans `evaluation/eval_report.json`, `evaluation/eval_report.md` et illustrés dans `evaluation/eval_charts.png` :

| Métrique | Résultat obtenu | Objectif | Statut |
| --- | ---: | ---: | :---: |
| Pertinence des passages (`Context Recall@4`) | **100,0 %** | ≥ 85 % | Atteint |
| Couverture factuelle des mots-clés attendus | **96,3 %** | ≥ 70 % | Atteint |
| Fidélité & présence systématique des citations | **100,0 %** | ≥ 90 % | Atteint |
| Détection hors-corpus (anti-hallucination) | **100,0 %** | 100 % | Atteint |
| Latence moyenne / P95 (mode local hors-ligne) | **2,62 ms / 3,08 ms** | < 1 500 ms | Atteint |

## 4. Analyse des erreurs et cas limites
- **Calibration du seuil d'incertitude** : les tests ont montré qu'un seuil unique (`0.22`) est optimal pour les embeddings denses neuronaux (`sentence-transformers`), mais trop strict pour l'espace creux `hashing_hybrid_2048d` (où les questions pertinentes se situent entre `0.11` et `0.39` contre `0.04–0.05` hors-corpus). La méthode `RAGService.effective_thresholds()` calibre donc automatiquement le seuil selon le type d'espace vectoriel actif.
- **Cas limites testés** : fichier non-PDF (`400`), PDF vide (`400`), doublon SHA-256 (`409`), document inexistant (`404`), question < 3 caractères (`422`), clé API invalide (`401`), et questions hors-programme (badge rouge d'incertitude).
