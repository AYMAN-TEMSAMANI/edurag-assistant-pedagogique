# Rapport d'Évaluation Automatisée du Pipeline RAG

- **Vector Store** : `local_cosine_store`
- **Embeddings** : `hashing_hybrid_2048d`
- **LLM** : `extractive_grounded_offline`
- **Jeu de test** : 12 questions (9 dans le corpus, 3 hors-corpus)

## Synthèse des métriques

| Métrique | Résultat | Cible |
| --- | ---: | ---: |
| Pertinence des passages (Recall@4) | **100.0%** | ≥ 85 % |
| Couverture factuelle des mots-clés | **96.3%** | ≥ 70 % |
| Fidélité & citation des sources | **100.0%** | ≥ 90 % |
| Détection hors-corpus (anti-hallucination) | **100.0%** | 100 % |
| Latence moyenne | **2.62 ms** | < 1500 ms |
| Latence P95 | **3.08 ms** | < 2500 ms |

## Détail par question (dans le corpus)

| ID | Recall@4 | Couverture | Citation | Confiance | Latence (ms) |
| --- | :---: | ---: | :---: | :---: | ---: |
| Q01 | ✅ | 100% | ✅ | high (0.25) | 2.9 |
| Q02 | ✅ | 100% | ✅ | medium (0.15) | 2.5 |
| Q03 | ✅ | 100% | ✅ | medium (0.11) | 2.5 |
| Q04 | ✅ | 67% | ✅ | medium (0.14) | 3.1 |
| Q05 | ✅ | 100% | ✅ | high (0.26) | 2.6 |
| Q06 | ✅ | 100% | ✅ | medium (0.17) | 2.8 |
| Q07 | ✅ | 100% | ✅ | high (0.39) | 2.6 |
| Q08 | ✅ | 100% | ✅ | medium (0.17) | 2.5 |
| Q09 | ✅ | 100% | ✅ | high (0.26) | 2.4 |

## Détail par question (hors-corpus / cas limites)

| ID | Refus incertain correct | Niveau | Score | Latence (ms) |
| --- | :---: | :---: | ---: | ---: |
| Q10 | ✅ | low | 0.04 | 2.4 |
| Q11 | ✅ | low | 0.05 | 2.5 |
| Q12 | ✅ | low | 0.05 | 2.5 |
