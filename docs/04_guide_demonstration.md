# Scénario de Démonstration de Bout en Bout (Soutenance)

Durée recommandée : **6 à 8 minutes** — Équipe : **TEMSAMANI Ayman** & **ZITI Rabab** (EMSI Tanger).

## Préparation avant la soutenance

```bash
# 1. Lancer la plateforme unifiée (FastAPI + EduRAG Notebook Studio sur le port 8000)
uvicorn src.api.main:app --host 127.0.0.1 --port 8000

# 2. (Optionnel) Client secondaire Streamlit sur le port 8501
streamlit run frontend/app.py
```

*(Ou en une seule commande avec Docker : `docker compose up --build`)*

## Déroulé en 6 étapes clés

### Étape 1 — Vérification de l'API, Swagger & CI GitHub Actions (1 min)
- Ouvrir `http://127.0.0.1:8000/docs` et exécuter `GET /health` : montrer **ChromaDB**, `paraphrase-multilingual-MiniLM-L12-v2` et **`gemini-2.5-flash-lite`**.
- Montrer sur GitHub le badge vert **EduRAG CI passing** (tests unitaires + build Docker vérifiés automatiquement).

### Étape 2 — Ingestion Multi-Modale PDF & Vision OCR (1 min)
- Ouvrir **EduRAG Notebook Studio** sur `http://127.0.0.1:8000`.
- Cliquer sur **« Charger les 3 cours de démo »** ou importer un support PDF contenant des formules/tableaux en images (ex. `Classification_Reg_Log.pdf`).
- Montrer l'extraction automatique **Vision OCR (`pypdfium2` + Gemini Vision)**, le comptage des chunks et la protection anti-doublon (`409 Conflict`).

### Étape 3 — Question pédagogique sourcée, Mathématiques KaTeX & Mémoire (1,5 min)
- Poser une question sur le cours (ex. *« Quelle est la formule de la régression logistique et de la log-vraisemblance ? »*).
- Mettre en évidence : les équations rendues en **KaTeX**, les **citations cliquables `[1]`** ouvrant l'inspecteur de source sur la page exacte, la **Trace RAG** dépliable et la mémoire conversationnelle SQLite sur une question de suivi.

### Étape 4 — Garde-fou Anti-Hallucination & Mode Opt-In Hors-Support (1 min)
- Poser une question hors-corpus : *« Messi ou Ronaldo ? »* ou *« Explique la relativité générale »*.
- Démontrer le refus par défaut (`allow_general_knowledge=false`) avec le bandeau **Incertitude élevée**, puis cliquer sur **`Expliquer quand même (Connaissances générales IA)`** pour afficher la réponse clairement balisée **Hors-support · IA Générale**.

### Étape 5 — Outils d'Apprentissage Avancés du Studio (1,5 min)
- **Stage 3D & Simulations :** simulation 3D WebGL interactive (Three.js) adaptée au sujet avec sliders temps réel.
- **Formulaire Interactif :** clic sur chaque paramètre d'une formule pour voir son rôle et le dessin animé associé.
- **Révision Examen & Voix :** **Quiz IA adaptatif**, **Flashcards 3D** et **Professeur Live (voix neurale `edge-tts`)**.

### Étape 6 — Preuve de qualité : Tests Automatisés & Benchmark RAG (1 min)

```powershell
$env:EMBEDDING_PROVIDER="tfidf"; $env:VECTOR_STORE_BACKEND="local"
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe evaluation/eval_rag.py
```

- Confirmer **100 % de tests passés (< 1 s)** et présenter les métriques de `evaluation/eval_report.json` (**100 % Recall@4**, **96,3 % couverture mots-clés**, **100 % fidélité des citations**, **100 % refus hors-corpus**).
