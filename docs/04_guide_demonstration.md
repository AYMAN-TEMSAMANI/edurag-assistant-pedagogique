# Scénario de Démonstration de Bout en Bout (Soutenance)

Durée recommandée : **5 à 7 minutes**.

## Préparation avant la soutenance
```bash
# 1. Générer les 3 supports de cours d'exemple (déjà inclus dans data/sample_courses/)
python scripts/generate_sample_courses.py

# 2. Lancer l'API FastAPI (Terminal 1)
uvicorn src.api.main:app --reload --port 8000

# 3. Lancer l'interface Streamlit (Terminal 2)
streamlit run frontend/app.py
```
*(Ou en une seule commande avec Docker : `docker compose up --build`)*

## Déroulé en 6 étapes clés

### Étape 1 — Vérification de l'API & Documentation Swagger (1 min)
- Ouvrir `http://localhost:8000/docs`.
- Exécuter `GET /health` : montrer la base vectorielle active (`chromadb`), le modèle d'embeddings et le fournisseur LLM.

### Étape 2 — Ingestion d'un support de cours PDF (1 min)
- Dans Streamlit (`📚 Bibliothèque de Cours`), importer `01_Architecture_Applications_IA.pdf` et `02_Evaluation_ML_et_RAG.pdf`.
- Montrer le comptage automatique des pages et des chunks indexés.
- **Bonus robustesse** : réimporter le même PDF → démontrer la protection anti-doublon (`409 Conflict`).

### Étape 3 — Question pédagogique sourcée (1 min)
- Dans `💬 Chat Pédagogique (RAG)`, poser :  
  *« Quelles sont les quatre couches d'une application intelligente et quel est le rôle du RAG ? »*
- Mettre en évidence : la réponse structurée, les citations `[Cours, p. X]`, le **badge vert de confiance**, la latence en ms et le panneau dépliable des **sources**.

### Étape 4 — Gestion d'un cas limite / Hors-corpus (1 min)
- Poser une question volontairement hors programme :  
  *« Quelle est la recette traditionnelle du tajine marocain aux pruneaux ? »*
- Démontrer que le système **refuse d'halluciner**, affiche le **badge rouge « Incertitude élevée »** et avertit explicitement l'étudiant.

### Étape 5 — Résumé de cours, Recommandations & Historique (1 min)
- Générer une fiche de révision dans `📝 Résumés de Cours` et montrer le bouton d'export `.md`.
- Chercher *« surapprentissage et métriques RAG »* dans `🧭 Recommandations`.
- Ouvrir `🕒 Historique & Suivi` pour montrer la persistance SQLite des échanges.

### Étape 6 — Preuve de qualité : Tests automatisés & Évaluation (1 min)
```bash
python -m unittest discover -s tests -v
python evaluation/eval_rag.py
```
Montrer les **10/10 tests passés** et le graphique `evaluation/eval_charts.png`.
