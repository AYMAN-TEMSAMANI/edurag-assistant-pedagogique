# Chapitre 1 — Cahier des Charges & Cadrage du Projet

**Module** : Développement d'Applications Intelligentes (Cycle Ingénieur)  
**Projet 01** : Assistant pédagogique intelligent basé sur le RAG (Questions-Réponses sourcées sur supports de cours)  
**Durée** : 4 semaines

## 1. Problématique
Les étudiants en cycle ingénieur accumulent des dizaines de supports de cours PDF volumineux (cours magistraux, TD, TP, bibliographies). Lors des révisions, retrouver une définition précise, synthétiser un chapitre ou vérifier une formule prend un temps considérable. Par ailleurs, l'usage direct d'un LLM générique expose les étudiants aux **hallucinations** (réponses plausibles mais fausses ou hors programme) et à l'absence de références vérifiables.

## 2. Utilisateurs cibles
- **Étudiants (utilisateurs principaux)** : posent des questions en langage naturel sur leurs cours, obtiennent des réponses sourcées avec numéro de page, génèrent des fiches de révision, reçoivent des recommandations de passages à réviser et consultent l'historique de leurs échanges.
- **Enseignants / Coordinateurs pédagogiques** : déposent, mettent à jour ou suppriment les supports de cours officiels (PDF) et supervisent la qualité des réponses via les retours étudiants (feedback 👍/👎).

## 3. Cas d'usage principaux
1. **CU-01 — Importer et indexer un support PDF** : extraction du texte, nettoyage, découpage (*chunking*) avec recouvrement, calcul des embeddings, stockage vectoriel dans ChromaDB et métadonnées dans SQLite (avec détection anti-doublon SHA-256).
2. **CU-02 — Gérer la bibliothèque de cours** : lister, prévisualiser les passages indexés et supprimer proprement un support (base relationnelle + vecteurs + fichier).
3. **CU-03 — Poser une question pédagogique (RAG)** : recherche des *top-k* passages pertinents, calcul du score de confiance, génération d'une réponse sourcée `[Cours, p. X]` et **signalement explicite d'incertitude** lorsque la question sort du périmètre des cours.
4. **CU-04 — Générer un résumé de cours** : synthèse rapide, standard ou fiche de révision complète avec extraction des notions clés et export Markdown.
5. **CU-05 — Recommander des ressources** : identification diversifiée des pages et supports les plus pertinents pour approfondir un thème précis.
6. **CU-06 — Consulter l'historique et évaluer une réponse** : reprise de discussions antérieures stockées dans SQLite et enregistrement de feedbacks qualité.

## 4. Critères mesurables de réussite
| Dimension | Indicateur | Seuil cible |
| --- | --- | --- |
| Recherche documentaire | Pertinence des passages (`Context Recall@4`) | ≥ 85 % |
| Fidélité des réponses | Taux de réponses sourcées et fidèles au contexte | ≥ 90 % |
| Anti-hallucination | Détection et refus des questions hors-corpus | 100 % |
| Performance | Latence moyenne API / P95 (hors appel LLM externe) | < 1 500 ms / < 2 500 ms |
| Qualité logicielle | Couverture des tests unitaires et d'intégration API | 100 % des endpoints critiques |

## 5. Valeur ajoutée de l'IA
- **Gain de temps** : accès instantané à l'information pertinente à travers plusieurs centaines de pages de cours.
- **Fiabilité pédagogique** : ancrage systématique dans les supports validés par l'enseignant (citation du document et de la page).
- **Accompagnement personnalisé** : résumés adaptatifs selon le niveau de détail et recommandations ciblées.

## 6. Limites identifiées et précautions éthiques
- **PDF scannés (images sans couche texte)** : l'extracteur `pypdf` rejette proprement les PDF sans texte exploitable avec un message d'erreur explicite (`400 Bad Request`) ; un module OCR (ex. Tesseract) constituerait une évolution naturelle.
- **Hallucinations résiduelles** : atténuées par un prompt système strict, une température basse (`0.15`), un seuil minimal de similarité et un badge visuel de confiance (`élevée`, `modérée`, `incertitude élevée`).
- **Confidentialité et droit d'auteur** : possibilité d'exécuter le système **100 % en local** (ChromaDB + SQLite + SentenceTransformers + Ollama) afin qu'aucun support propriétaire ne quitte le réseau de l'établissement.
- **Usage responsable** : l'outil assiste la révision et la compréhension ; il ne remplace pas l'étude critique ni l'enseignant.
