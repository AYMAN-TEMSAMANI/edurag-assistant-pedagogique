# Chapitre 5 — Architecture Dual-Mode, Fine-Tuning LoRA (Qwen2.5-1.5B) & Chaîne MLOps (DVC + MLflow)

Ce guide explique comment utiliser, entraîner, servir localement et comparer les **2 approches d'EduRAG** tout en assurant la traçabilité complète avec **DVC** et **MLflow**.

---

## 1. Vue d'ensemble Dual-Mode

EduRAG propose deux approches sélectionnables à la volée depuis l'interface (**Notebook Studio** & **Streamlit**) ou via le paramètre `llm_mode` (`"gemini"` | `"local"`) sur l'API REST :

| Critère | Approche 1 — ☁️ Cloud (Gemini API) | Approche 2 — 💻 Local Fine-tuné (Qwen2.5-1.5B / Ollama) |
| --- | --- | --- |
| **Modèle** | `gemini-2.0-flash` (API Cloud) | `Qwen/Qwen2.5-1.5B-Instruct` + adaptateur LoRA (`edurag-local`) |
| **Confidentialité** | Envoi des extraits vers l'API Google | **100 % local et hors-ligne** |
| **Empreinte disque** | 0 Go local | ~0,98 Go (quantifié Q4_K_M dans Ollama) |
| **Capacités Studio** | Vision OCR, Nano Banana, Stages 3D, RAG | RAG 3-niveaux, Citations, Résumés, Quiz, Flashcards |
| **Activation** | Par défaut (`llm_mode="gemini"`) | Sélecteur UI `💻 Local` ou `llm_mode="local"` |

Vérifier la disponibilité des deux approches via l'API :

```bash
curl http://127.0.0.1:8000/models/approaches
```

---

## 2. Pipeline reproductible DVC (3 stages)

Le fichier [dvc.yaml](../dvc.yaml) orchestre automatiquement les 3 étapes paramétrées par [params.yaml](../params.yaml) :

```text
prepare_data  ──▶  train (LoRA / QLoRA + MLflow)  ──▶  evaluate (Benchmark + MLflow)
```

### Exécuter tout le pipeline en une commande

```bash
# Rejouer les 3 stages DVC (prepare_data -> train -> evaluate)
dvc repro

# Afficher les métriques suivies par DVC
dvc metrics show
```

### Exécuter chaque stage manuellement

```bash
# 1. Générer le dataset SFT JSONL (train/val/test) depuis data/sample_courses/
python training/prepare_dataset.py --params params.yaml

# 2. Fine-tuning LoRA/QLoRA
# Mode léger CPU (rapide, par défaut dans params.yaml : light_mode: true) :
python training/train_lora.py --params params.yaml --light

# Mode complet GPU CUDA (QLoRA 4-bit NF4 via transformers + peft) :
python training/train_lora.py --params params.yaml --full

# 3. Benchmark comparatif des 3 configurations (Gemini vs Qwen base vs Qwen fine-tuné)
python evaluation/benchmark_approaches.py --params params.yaml
```

Les rapports comparatifs sont générés automatiquement dans `evaluation/reports/` :
- `evaluation/reports/benchmark_approaches.json`
- `evaluation/reports/benchmark_approaches.md`
- `evaluation/reports/benchmark_approaches.png`

---

## 3. Servir le modèle local avec Ollama (`edurag-local`)

1. Installez [Ollama](https://ollama.com).
2. Téléchargez le modèle léger de base (~0,98 Go) :
   ```bash
   ollama pull qwen2.5:1.5b
   ```
3. Créez le modèle spécialisé `edurag-local` depuis [models/Modelfile](../models/Modelfile) :
   ```bash
   python training/export_ollama.py
   # ou directement :
   ollama create edurag-local -f models/Modelfile
   ```
4. Testez rapidement dans Ollama :
   ```bash
   ollama run edurag-local "Présente ton rôle en deux phrases."
   ```
5. Dans **EduRAG Notebook Studio** (`http://127.0.0.1:8000/`), cliquez sur **`💻 Local`** dans la barre supérieure pour basculer instantanément sur `edurag-local`.

---

## 4. Suivi des expériences avec MLflow

Toutes les exécutions de `training/train_lora.py` et `evaluation/benchmark_approaches.py` sont automatiquement enregistrées dans MLflow (hyperparamètres LoRA, courbes de loss, métriques comparatives et artefacts).

### En local (sans Docker)

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Ouvrez ensuite `http://127.0.0.1:5000`.

### Via Docker Compose (profil `mlops`)

```bash
docker compose --profile mlops up -d mlflow
```

L'interface MLflow est accessible sur `http://localhost:5000` sans impacter la stack par défaut (`docker compose up`).

---

## 5. Vérification des tests automatisés

```bash
# Windows PowerShell
$env:EMBEDDING_PROVIDER="tfidf"; $env:VECTOR_STORE_BACKEND="local"; python -m unittest discover -s tests -v

# Linux / macOS
EMBEDDING_PROVIDER=tfidf VECTOR_STORE_BACKEND=local python -m unittest discover -s tests -v
```
