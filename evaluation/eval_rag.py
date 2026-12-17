"""Script d'évaluation automatisée du pipeline RAG (Chapitre 3).

Mesure :
- Pertinence des passages (Context Recall@k)
- Couverture factuelle / Fidélité des réponses (Keyword & Citation Groundedness)
- Détection des réponses hors-corpus (Refusal Rate / Anti-hallucination)
- Latence moyenne et P95 (en millisecondes)
"""

from __future__ import annotations

import json
import statistics
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.generate_sample_courses import build_sample_pdfs
from src.ai.embeddings import normalize_for_lexical
from src.config import Settings
from src.services.rag_service import RAGService


def run_evaluation() -> dict:
    sample_dir = PROJECT_ROOT / "data" / "sample_courses"
    if not list(sample_dir.glob("*.pdf")):
        build_sample_pdfs(sample_dir)

    dataset = json.loads(
        (PROJECT_ROOT / "evaluation" / "eval_dataset.json").read_text(encoding="utf-8")
    )

    with tempfile.TemporaryDirectory(prefix="rag_eval_") as tmpdir:
        tmp_path = Path(tmpdir)
        settings = Settings(
            data_dir=tmp_path,
            uploads_dir=tmp_path / "uploads",
            sqlite_path=tmp_path / "eval.db",
            chroma_dir=tmp_path / "chroma",
            embedding_provider="auto",
            llm_provider="extractive",
        )
        service = RAGService(settings)

        # Ingestion du corpus de test
        for pdf_path in sorted(sample_dir.glob("*.pdf")):
            service.ingest_pdf_bytes(
                filename=pdf_path.name,
                content=pdf_path.read_bytes(),
                course_name="Développement d'Applications IA",
            )

        in_corpus_results = []
        oos_results = []
        all_latencies = []

        for item in dataset:
            res = service.answer_question(question=item["question"], top_k=4)
            all_latencies.append(res["latency_ms"])

            if item["in_corpus"]:
                retrieved_titles = [s["document_title"] for s in res["sources"]]
                doc_match = any(
                    item["expected_doc_substr"].lower().replace("_", " ") in t.lower()
                    for t in retrieved_titles
                )
                norm_answer = normalize_for_lexical(res["answer"])
                expected_kws = item["expected_keywords"]
                matched_kws = [kw for kw in expected_kws if kw in norm_answer]
                kw_coverage = len(matched_kws) / max(1, len(expected_kws))
                has_citation = "[" in res["answer"] and "p." in res["answer"]
                faithful = has_citation and res["confidence_level"] in ("high", "medium")

                in_corpus_results.append(
                    {
                        "id": item["id"],
                        "question": item["question"],
                        "doc_recall_hit": doc_match,
                        "keyword_coverage": round(kw_coverage, 3),
                        "has_citation": has_citation,
                        "faithful": faithful,
                        "confidence_level": res["confidence_level"],
                        "confidence_score": res["confidence_score"],
                        "latency_ms": res["latency_ms"],
                    }
                )
            else:
                refused_correctly = (
                    res["confidence_level"] == "low" and res["uncertainty_warning"] is not None
                )
                oos_results.append(
                    {
                        "id": item["id"],
                        "question": item["question"],
                        "refused_correctly": refused_correctly,
                        "confidence_level": res["confidence_level"],
                        "confidence_score": res["confidence_score"],
                        "latency_ms": res["latency_ms"],
                    }
                )

    context_recall = sum(r["doc_recall_hit"] for r in in_corpus_results) / len(in_corpus_results)
    avg_kw_coverage = statistics.mean(r["keyword_coverage"] for r in in_corpus_results)
    faithfulness_rate = sum(r["faithful"] for r in in_corpus_results) / len(in_corpus_results)
    oos_refusal_rate = sum(r["refused_correctly"] for r in oos_results) / len(oos_results)
    mean_latency = statistics.mean(all_latencies)
    sorted_lat = sorted(all_latencies)
    p95_latency = sorted_lat[min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))]

    summary = {
        "embedding_provider": service.embeddings.name,
        "vector_store": service.vector_store.backend_name,
        "llm_provider": service.llm.name,
        "total_questions": len(dataset),
        "in_corpus_count": len(in_corpus_results),
        "out_of_corpus_count": len(oos_results),
        "metrics": {
            "context_recall_at_4": round(context_recall, 4),
            "answer_keyword_coverage": round(avg_kw_coverage, 4),
            "citation_faithfulness_rate": round(faithfulness_rate, 4),
            "out_of_corpus_refusal_rate": round(oos_refusal_rate, 4),
            "mean_latency_ms": round(mean_latency, 2),
            "p95_latency_ms": round(p95_latency, 2),
        },
        "in_corpus_details": in_corpus_results,
        "out_of_corpus_details": oos_results,
    }

    eval_dir = PROJECT_ROOT / "evaluation"
    (eval_dir / "eval_report.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _write_markdown_report(summary, eval_dir / "eval_report.md")
    _generate_chart(summary, eval_dir / "eval_charts.png")
    return summary


def _write_markdown_report(summary: dict, out_path: Path) -> None:
    m = summary["metrics"]
    lines = [
        "# Rapport d'Évaluation Automatisée du Pipeline RAG",
        "",
        f"- **Vector Store** : `{summary['vector_store']}`",
        f"- **Embeddings** : `{summary['embedding_provider']}`",
        f"- **LLM** : `{summary['llm_provider']}`",
        f"- **Jeu de test** : {summary['total_questions']} questions ({summary['in_corpus_count']} dans le corpus, {summary['out_of_corpus_count']} hors-corpus)",
        "",
        "## Synthèse des métriques",
        "",
        "| Métrique | Résultat | Cible |",
        "| --- | ---: | ---: |",
        f"| Pertinence des passages (Recall@4) | **{m['context_recall_at_4']:.1%}** | ≥ 85 % |",
        f"| Couverture factuelle des mots-clés | **{m['answer_keyword_coverage']:.1%}** | ≥ 70 % |",
        f"| Fidélité & citation des sources | **{m['citation_faithfulness_rate']:.1%}** | ≥ 90 % |",
        f"| Détection hors-corpus (anti-hallucination) | **{m['out_of_corpus_refusal_rate']:.1%}** | 100 % |",
        f"| Latence moyenne | **{m['mean_latency_ms']:.2f} ms** | < 1500 ms |",
        f"| Latence P95 | **{m['p95_latency_ms']:.2f} ms** | < 2500 ms |",
        "",
        "## Détail par question (dans le corpus)",
        "",
        "| ID | Recall@4 | Couverture | Citation | Confiance | Latence (ms) |",
        "| --- | :---: | ---: | :---: | :---: | ---: |",
    ]
    for r in summary["in_corpus_details"]:
        lines.append(
            f"| {r['id']} | {'✅' if r['doc_recall_hit'] else '❌'} | "
            f"{r['keyword_coverage']:.0%} | {'✅' if r['has_citation'] else '❌'} | "
            f"{r['confidence_level']} ({r['confidence_score']:.2f}) | {r['latency_ms']:.1f} |"
        )
    lines += [
        "",
        "## Détail par question (hors-corpus / cas limites)",
        "",
        "| ID | Refus incertain correct | Niveau | Score | Latence (ms) |",
        "| --- | :---: | :---: | ---: | ---: |",
    ]
    for r in summary["out_of_corpus_details"]:
        lines.append(
            f"| {r['id']} | {'✅' if r['refused_correctly'] else '❌'} | "
            f"{r['confidence_level']} | {r['confidence_score']:.2f} | {r['latency_ms']:.1f} |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _generate_chart(summary: dict, out_path: Path) -> None:
    m = summary["metrics"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150)
    fig.patch.set_facecolor("white")

    labels = ["Recall@4", "Couverture\nfactuelle", "Fidélité\ncitée", "Refus\nhors-corpus"]
    values = [
        m["context_recall_at_4"] * 100,
        m["answer_keyword_coverage"] * 100,
        m["citation_faithfulness_rate"] * 100,
        m["out_of_corpus_refusal_rate"] * 100,
    ]
    colors = ["#2563EB", "#0EA5E9", "#10B981", "#6366F1"]
    bars = ax1.bar(labels, values, color=colors, width=0.58, edgecolor="#1E293B", linewidth=0.5)
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("Score (%)")
    ax1.set_title("Qualité du pipeline RAG", fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, values):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 2.5,
            f"{val:.0f}%",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=9,
        )

    all_ids = [r["id"] for r in summary["in_corpus_details"]] + [
        r["id"] for r in summary["out_of_corpus_details"]
    ]
    all_scores = [r["confidence_score"] for r in summary["in_corpus_details"]] + [
        r["confidence_score"] for r in summary["out_of_corpus_details"]
    ]
    bar_colors = ["#2563EB"] * len(summary["in_corpus_details"]) + ["#EF4444"] * len(
        summary["out_of_corpus_details"]
    )
    ax2.bar(all_ids, all_scores, color=bar_colors, width=0.65)
    th = 0.10 if summary["embedding_provider"].startswith("hashing_") else 0.22
    ax2.axhline(th, color="#DC2626", linestyle="--", linewidth=1.2, label=f"Seuil d'incertitude ({th:.2f})")
    ax2.set_ylim(0, 1.0)
    ax2.set_ylabel("Score de confiance")
    ax2.set_title("Séparation Dans-Corpus (bleu) vs Hors-Corpus (rouge)", fontweight="bold")
    ax2.tick_params(axis="x", rotation=45, labelsize=8)
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    report = run_evaluation()
    print(json.dumps(report["metrics"], indent=2, ensure_ascii=False))
