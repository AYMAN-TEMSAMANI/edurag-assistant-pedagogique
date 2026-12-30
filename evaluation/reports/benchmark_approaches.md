# Benchmark Comparatif Dual-Mode — EduRAG (Gemini API vs Qwen2.5-1.5B Local)

- **Date UTC** : `2026-12-29T14:01:20.296855+00:00`
- **Dataset d'évaluation** : `evaluation/eval_dataset.json` (12 questions)
- **Embeddings utilisés** : `tfidf`

## Tableau comparatif des 3 approches

| Approche | Mode d'exécution | Similarité Cosinus | ROUGE-L (F1) | Citations / Ancrage | Refus Hors-Cours | Latence moy. (s) | Taille modèle (Go) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Approche 1 : Gemini API (Cloud)** | `offline_fallback` | 0.640 | 0.568 | 100.0% | 100.0% | 0.081 s | 0.00 Go |
| **Approche 2a : Qwen2.5-1.5B base (Ollama)** | `offline_fallback` | 0.640 | 0.568 | 100.0% | 100.0% | 0.054 s | 0.98 Go |
| **Approche 2b : Qwen2.5-1.5B LoRA (edurag-local)** | `offline_fallback` | 0.640 | 0.568 | 100.0% | 100.0% | 0.080 s | 1.01 Go |

> **Note** : Si `GEMINI_API_KEY` n'est pas configurée ou si Ollama (`qwen2.5:1.5b` / `edurag-local`) n'est pas démarré localement, l'approche bascule en `offline_fallback` (synthétiseur extractif sourcé) afin que le pipeline DVC/CI reste 100 % exécutable hors-ligne.
