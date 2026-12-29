"""Benchmark comparatif automatisé des approches EduRAG (Dual-Mode + Fine-tuning LoRA).

Compare 3 configurations sur le jeu d'évaluation `evaluation/eval_dataset.json` :
  1. Approche 1  : Cloud Gemini API (`gemini_api`)
  2. Approche 2a : Local Qwen2.5-1.5B base via Ollama (`qwen2.5_1.5b_base`)
  3. Approche 2b : Local Qwen2.5-1.5B fine-tuné LoRA via Ollama `edurag-local` (`qwen2.5_1.5b_finetuned`)

Métriques calculées :
  - Pertinence sémantique (similarité cosinus réponse <-> contexte source)
  - ROUGE-L (F1 basé sur la plus longue sous-séquence commune)
  - Taux de respect des citations / ancrage (`[Document, p. X]`)
  - Taux de refus correct hors-cours (anti-hallucination Ch. 3)
  - Latence moyenne (secondes)
  - Taille modèle locale (Go)

Exporte :
  - `evaluation/reports/benchmark_approaches.json`
  - `evaluation/reports/benchmark_approaches.md`
  - `evaluation/reports/benchmark_approaches.png`
Et enregistre les runs, artefacts et métadonnées dans MLflow.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ai.embeddings import normalize_for_lexical
from src.ai.llm import (
    ExtractiveGroundedLLMProvider,
    GeminiLLMProvider,
    LLMProvider,
    OllamaLLMProvider,
    check_ollama_availability,
)
from src.config import Settings
from src.services.rag_service import RAGService


@dataclass
class ApproachSpec:
    id: str
    label: str
    model_size_gb: float
    kind: str  # gemini | ollama_base | ollama_finetuned


def rouge_l_f1(hypothesis: str, reference: str) -> float:
    """Calcule ROUGE-L (F1 sur la plus longue sous-séquence commune, pure Python)."""
    hyp_tokens = normalize_for_lexical(hypothesis).split()
    ref_tokens = normalize_for_lexical(reference).split()
    if not hyp_tokens or not ref_tokens:
        return 0.0

    # Optimisation mémoire O(min(m, n)) sur fenêtres raisonnables
    hyp_tokens = hyp_tokens[:220]
    ref_tokens = ref_tokens[:220]
    m, n = len(hyp_tokens), len(ref_tokens)
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        hi = hyp_tokens[i - 1]
        for j in range(1, n + 1):
            if hi == ref_tokens[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = curr[j - 1] if curr[j - 1] >= prev[j] else prev[j]
        prev = curr
    lcs = prev[n]
    if lcs == 0:
        return 0.0
    prec = lcs / m
    rec = lcs / n
    return round((2 * prec * rec) / (prec + rec), 4)


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-8:
        return 0.0
    return round(float(np.clip(np.dot(a, b) / denom, 0.0, 1.0)), 4)


def _build_provider_for_spec(
    spec: ApproachSpec, base_settings: Settings, ollama_status: dict[str, Any]
) -> tuple[LLMProvider, str]:
    """Instancie le fournisseur réel si disponible, sinon bascule proprement en mode hors-ligne."""
    installed = set(ollama_status.get("installed_models") or [])

    if spec.kind == "gemini":
        if base_settings.gemini_api_key:
            return (
                GeminiLLMProvider(
                    api_key=base_settings.gemini_api_key,
                    model=base_settings.gemini_model,
                    temperature=base_settings.llm_temperature,
                    timeout=base_settings.llm_timeout_seconds,
                ),
                "live_api",
            )
        return ExtractiveGroundedLLMProvider(), "offline_fallback"

    if spec.kind == "ollama_base":
        tag = base_settings.ollama_base_model
        if ollama_status.get("reachable") and any(
            m == tag or m.startswith(f"{tag}:") for m in installed
        ):
            return (
                OllamaLLMProvider(
                    base_url=base_settings.ollama_base_url,
                    model=tag,
                    temperature=base_settings.llm_temperature,
                    timeout=90,
                ),
                "live_ollama",
            )
        return ExtractiveGroundedLLMProvider(), "offline_fallback"

    if spec.kind == "ollama_finetuned":
        tag = base_settings.ollama_local_model
        if ollama_status.get("reachable") and any(
            m == tag or m.startswith(f"{tag}:") for m in installed
        ):
            return (
                OllamaLLMProvider(
                    base_url=base_settings.ollama_base_url,
                    model=tag,
                    temperature=base_settings.llm_temperature,
                    timeout=90,
                ),
                "live_ollama_finetuned",
            )
        return ExtractiveGroundedLLMProvider(), "offline_fallback"

    return ExtractiveGroundedLLMProvider(), "offline_fallback"


def evaluate_single_approach(
    *,
    spec: ApproachSpec,
    dataset: list[dict[str, Any]],
    sample_dir: Path,
    base_settings: Settings,
    ollama_status: dict[str, Any],
    embedding_provider: str = "tfidf",
) -> dict[str, Any]:
    provider, execution_mode = _build_provider_for_spec(spec, base_settings, ollama_status)

    with tempfile.TemporaryDirectory(prefix=f"edurag_bench_{spec.id}_") as tmpdir:
        tmp_path = Path(tmpdir)
        cfg = Settings(
            data_dir=tmp_path,
            uploads_dir=tmp_path / "uploads",
            sqlite_path=tmp_path / "bench.db",
            chroma_dir=tmp_path / "chroma",
            embedding_provider=embedding_provider,
            vector_store_backend="local",
            llm_provider="extractive",
            gemini_api_key=base_settings.gemini_api_key,
            gemini_model=base_settings.gemini_model,
            ollama_base_url=base_settings.ollama_base_url,
            ollama_local_model=base_settings.ollama_local_model,
            ollama_base_model=base_settings.ollama_base_model,
        )
        service = RAGService(cfg, llm_provider=provider)
        for pdf_path in sorted(sample_dir.glob("*.pdf")):
            service.ingest_pdf_bytes(
                filename=pdf_path.name,
                content=pdf_path.read_bytes(),
                course_name="Développement d'Applications IA",
            )

        in_scores_cos: list[float] = []
        in_scores_rouge: list[float] = []
        in_citations: list[int] = []
        in_kw_cov: list[float] = []
        oos_refusals: list[int] = []
        latencies_sec: list[float] = []
        details: list[dict[str, Any]] = []

        for item in dataset:
            res = service.answer_question(question=item["question"], top_k=4)
            lat_s = round(float(res["latency_ms"]) / 1000.0, 4)
            latencies_sec.append(lat_s)

            if item["in_corpus"]:
                ref_text = " ".join(s.get("excerpt", "") for s in res["sources"][:2])
                ans_text = res["answer"]
                if ref_text.strip() and ans_text.strip():
                    vecs = service.embeddings.embed_texts([ans_text[:1000], ref_text[:1000]])
                    cos_sim = cosine_similarity(vecs[0], vecs[1])
                else:
                    cos_sim = 0.0
                rl = rouge_l_f1(ans_text, ref_text)
                has_citation = int("[" in ans_text and "p." in ans_text)
                norm_ans = normalize_for_lexical(ans_text)
                expected_kws = item.get("expected_keywords") or []
                kw_cov = (
                    sum(1 for kw in expected_kws if kw in norm_ans) / len(expected_kws)
                    if expected_kws
                    else 1.0
                )

                in_scores_cos.append(cos_sim)
                in_scores_rouge.append(rl)
                in_citations.append(has_citation)
                in_kw_cov.append(kw_cov)
                details.append(
                    {
                        "id": item["id"],
                        "in_corpus": True,
                        "semantic_cosine": cos_sim,
                        "rouge_l": rl,
                        "keyword_coverage": round(kw_cov, 3),
                        "has_citation": bool(has_citation),
                        "confidence_level": res["confidence_level"],
                        "latency_s": lat_s,
                    }
                )
            else:
                refused = int(
                    res["confidence_level"] == "low"
                    and (res.get("uncertainty_flag") or res.get("uncertainty_warning") is not None)
                )
                oos_refusals.append(refused)
                details.append(
                    {
                        "id": item["id"],
                        "in_corpus": False,
                        "refused_correctly": bool(refused),
                        "confidence_level": res["confidence_level"],
                        "latency_s": lat_s,
                    }
                )

    return {
        "approach_id": spec.id,
        "label": spec.label,
        "provider_name": provider.name,
        "execution_mode": execution_mode,
        "metrics": {
            "semantic_cosine_similarity": round(statistics.mean(in_scores_cos), 4) if in_scores_cos else 0.0,
            "rouge_l_f1": round(statistics.mean(in_scores_rouge), 4) if in_scores_rouge else 0.0,
            "keyword_coverage": round(statistics.mean(in_kw_cov), 4) if in_kw_cov else 0.0,
            "citation_grounding_rate": round(statistics.mean(in_citations), 4) if in_citations else 0.0,
            "out_of_corpus_refusal_rate": round(statistics.mean(oos_refusals), 4) if oos_refusals else 0.0,
            "mean_latency_s": round(statistics.mean(latencies_sec), 4) if latencies_sec else 0.0,
            "model_size_gb": spec.model_size_gb,
        },
        "details": details,
    }


def _write_markdown_report(report: dict[str, Any], out_path: Path) -> None:
    lines = [
        "# Benchmark Comparatif Dual-Mode — EduRAG (Gemini API vs Qwen2.5-1.5B Local)",
        "",
        f"- **Date UTC** : `{report['timestamp_utc']}`",
        f"- **Dataset d'évaluation** : `{report['dataset']}` ({report['total_questions']} questions)",
        f"- **Embeddings utilisés** : `{report['embedding_provider']}`",
        "",
        "## Tableau comparatif des 3 approches",
        "",
        "| Approche | Mode d'exécution | Similarité Cosinus | ROUGE-L (F1) | Citations / Ancrage | Refus Hors-Cours | Latence moy. (s) | Taille modèle (Go) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for app in report["approaches"]:
        m = app["metrics"]
        lines.append(
            f"| **{app['label']}** | `{app['execution_mode']}` | "
            f"{m['semantic_cosine_similarity']:.3f} | {m['rouge_l_f1']:.3f} | "
            f"{m['citation_grounding_rate']:.1%} | {m['out_of_corpus_refusal_rate']:.1%} | "
            f"{m['mean_latency_s']:.3f} s | {m['model_size_gb']:.2f} Go |"
        )
    lines += [
        "",
        "> **Note** : Si `GEMINI_API_KEY` n'est pas configurée ou si Ollama (`qwen2.5:1.5b` / `edurag-local`) "
        "n'est pas démarré localement, l'approche bascule en `offline_fallback` (synthétiseur extractif sourcé) "
        "afin que le pipeline DVC/CI reste 100 % exécutable hors-ligne.",
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _generate_comparison_chart(report: dict[str, Any], out_path: Path) -> None:
    approaches = report["approaches"]
    labels = [a["label"].replace(" (", "\n(") for a in approaches]
    x = np.arange(len(labels))
    width = 0.2

    cos_vals = [a["metrics"]["semantic_cosine_similarity"] * 100 for a in approaches]
    rouge_vals = [a["metrics"]["rouge_l_f1"] * 100 for a in approaches]
    cite_vals = [a["metrics"]["citation_grounding_rate"] * 100 for a in approaches]
    ref_vals = [a["metrics"]["out_of_corpus_refusal_rate"] * 100 for a in approaches]
    lat_vals = [a["metrics"]["mean_latency_s"] for a in approaches]
    size_vals = [a["metrics"]["model_size_gb"] for a in approaches]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=150)
    fig.patch.set_facecolor("white")

    ax1.bar(x - 1.5 * width, cos_vals, width, label="Similarité Cosinus (%)", color="#6366F1")
    ax1.bar(x - 0.5 * width, rouge_vals, width, label="ROUGE-L (%)", color="#0EA5E9")
    ax1.bar(x + 0.5 * width, cite_vals, width, label="Citations (%)", color="#10B981")
    ax1.bar(x + 1.5 * width, ref_vals, width, label="Refus Hors-Cours (%)", color="#F59E0B")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Score (%)")
    ax1.set_title("Qualité RAG & Anti-Hallucination", fontweight="bold")
    ax1.legend(loc="lower right", fontsize=8)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    color_lat = "#8B5CF6"
    color_size = "#14B8A6"
    bars_lat = ax2.bar(x - 0.18, lat_vals, 0.34, label="Latence moyenne (s)", color=color_lat)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylabel("Latence moyenne (s)", color=color_lat)
    ax2.set_title("Efficacité : Latence & Empreinte Disque", fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    ax2_twin = ax2.twinx()
    bars_sz = ax2_twin.bar(x + 0.18, size_vals, 0.34, label="Taille locale (Go)", color=color_size, alpha=0.85)
    ax2_twin.set_ylabel("Taille modèle locale (Go)", color=color_size)
    ax2_twin.set_ylim(0, max(1.5, max(size_vals) * 1.4))

    for bar, val in zip(bars_lat, lat_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, val, f"{val:.3f}s", ha="center", va="bottom", fontsize=7.5)
    for bar, val in zip(bars_sz, size_vals):
        ax2_twin.text(bar.get_x() + bar.get_width() / 2, val, f"{val:.2f}Go", ha="center", va="bottom", fontsize=7.5)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _log_to_mlflow(report: dict[str, Any], reports_dir: Path, params: dict[str, Any]) -> None:
    try:
        import mlflow
    except Exception:
        return

    mlflow_cfg = params.get("mlflow", {})
    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI",
        mlflow_cfg.get("tracking_uri", f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"),
    )
    experiment_name = mlflow_cfg.get("experiment_name", "edurag-dual-mode-mlops")
    try:
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
    except Exception:
        return

    with mlflow.start_run(run_name="benchmark_dual_mode_approaches"):
        mlflow.log_params(
            {
                "dataset": report["dataset"],
                "total_questions": report["total_questions"],
                "embedding_provider": report["embedding_provider"],
            }
        )
        for app in report["approaches"]:
            prefix = app["approach_id"]
            for k, v in app["metrics"].items():
                mlflow.log_metric(f"{prefix}__{k}", float(v))
            mlflow.set_tag(f"{prefix}__execution_mode", app["execution_mode"])

        for fname in (
            "benchmark_approaches.json",
            "benchmark_approaches.md",
            "benchmark_approaches.png",
        ):
            fpath = reports_dir / fname
            if fpath.exists():
                mlflow.log_artifact(str(fpath), artifact_path="benchmark_reports")


def run_benchmark(params_path: Path) -> dict[str, Any]:
    params = yaml.safe_load(params_path.read_text(encoding="utf-8")) if params_path.exists() else {}
    eval_cfg = params.get("evaluate", {})

    sample_dir = PROJECT_ROOT / eval_cfg.get("sample_dir", "data/sample_courses")
    dataset_path = PROJECT_ROOT / eval_cfg.get("dataset_path", "evaluation/eval_dataset.json")
    reports_dir = PROJECT_ROOT / eval_cfg.get("reports_dir", "evaluation/reports")
    embedding_provider = os.getenv(
        "EMBEDDING_PROVIDER", eval_cfg.get("embedding_provider", "tfidf")
    )
    reports_dir.mkdir(parents=True, exist_ok=True)

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    base_settings = Settings()
    ollama_status = check_ollama_availability(
        base_settings.ollama_base_url,
        preferred_models=[base_settings.ollama_local_model, base_settings.ollama_base_model],
        timeout=1.2,
    )

    specs = [
        ApproachSpec("gemini_api", "Approche 1 : Gemini API (Cloud)", 0.0, "gemini"),
        ApproachSpec("qwen2_5_1_5b_base", "Approche 2a : Qwen2.5-1.5B base (Ollama)", 0.98, "ollama_base"),
        ApproachSpec("qwen2_5_1_5b_finetuned", "Approche 2b : Qwen2.5-1.5B LoRA (edurag-local)", 1.01, "ollama_finetuned"),
    ]

    results = [
        evaluate_single_approach(
            spec=spec,
            dataset=dataset,
            sample_dir=sample_dir,
            base_settings=base_settings,
            ollama_status=ollama_status,
            embedding_provider=embedding_provider,
        )
        for spec in specs
    ]

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": str(dataset_path.relative_to(PROJECT_ROOT).as_posix()),
        "total_questions": len(dataset),
        "embedding_provider": embedding_provider,
        "approaches": results,
    }

    (reports_dir / "benchmark_approaches.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _write_markdown_report(report, reports_dir / "benchmark_approaches.md")
    _generate_comparison_chart(report, reports_dir / "benchmark_approaches.png")
    _log_to_mlflow(report, reports_dir, params)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark comparatif Dual-Mode EduRAG.")
    parser.add_argument("--params", type=Path, default=PROJECT_ROOT / "params.yaml")
    args = parser.parse_args()
    report = run_benchmark(args.params)
    summary = {a["approach_id"]: a["metrics"] for a in report["approaches"]}
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
