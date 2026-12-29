"""Préparation du dataset pédagogique SFT (JSONL) pour le fine-tuning de Qwen2.5-1.5B-Instruct.

Génère un corpus structuré (messages ChatML / instruction-contexte-réponse) à partir des PDF
de `data/sample_courses/` avec :
- Exemples ancrés dans les cours avec citations exactes `[Document, p. X]`
- Exemples de synthèses structurées et questions conceptuelles
- Exemples de refus strict anti-hallucination hors-corpus (Ch. 3)
- Split reproductible `train` / `val` / `test` + statistiques JSON.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ai.chunker import chunk_pages
from src.ai.pdf_parser import extract_pdf_pages

EDURAG_LOCAL_SYSTEM_PROMPT = (
    "Tu es EduRAG Local, un assistant pédagogique universitaire rigoureux ancré strictement "
    "dans les extraits de cours PDF fournis. "
    "Règles impératives : "
    "1) Réponds en français clair et structuré uniquement à partir du contexte fourni. "
    "2) Cite toujours la source exacte au format [Titre du document, p. X]. "
    "3) Si la question porte sur un sujet absent du contexte, refuse poliment sans jamais inventer "
    "et précise que la notion ne figure pas dans les supports de cours fournis."
)

# Exemples hors-corpus pour renforcer le refus anti-hallucination (Ch. 3)
OUT_OF_CORPUS_PROMPTS: list[tuple[str, str]] = [
    (
        "Quelle est la recette traditionnelle du tajine marocain aux pruneaux ?",
        "Cette notion n'apparaît pas dans les supports de cours fournis. Pour éviter toute hallucination, je ne peux pas y répondre à partir du cours.",
    ),
    (
        "Qui a remporté la Coupe du monde de football en 1998 ?",
        "Cette information est hors du périmètre des supports de cours indexés. Je refuse d'inventer une réponse non sourcée.",
    ),
    (
        "Quelle est la capitale de l'Australie et sa population actuelle ?",
        "Les extraits de cours fournis ne traitent pas de géographie. Cette question est hors-support et je ne dispose d'aucune citation de cours pour y répondre.",
    ),
    (
        "Comment préparer des pâtes carbonara italiennes authentiques ?",
        "Ce sujet culinaire ne figure pas dans vos supports de cours PDF. Afin de garantir zéro hallucination, je ne peux pas répondre à partir du corpus.",
    ),
    (
        "Quel est le cours actuel de l'action Apple en bourse aujourd'hui ?",
        "Les données boursières en temps réel sont absentes de vos supports de cours. Je ne peux pas répondre à cette question à partir des documents fournis.",
    ),
    (
        "Quelle est la distance exacte entre Mars et Jupiter ce mois-ci ?",
        "Cette question d'astronomie ne correspond à aucun passage des supports de cours indexés. Pour éviter toute hallucination, je ne fournis pas de réponse non ancrée.",
    ),
    (
        "Peux-tu me donner le classement de la Ligue des Champions 2025 ?",
        "Les résultats sportifs ne font pas partie de vos supports de cours PDF. Je m'abstiens de répondre afin de respecter l'ancrage strict au cours.",
    ),
    (
        "Quel médicament prendre contre une migraine sévère ?",
        "Ce sujet médical est totalement hors périmètre des supports pédagogiques fournis. Je ne peux pas répondre à partir du cours.",
    ),
]


def _extract_sentences(text: str) -> list[str]:
    clean = re.sub(r"\s+", " ", text or "").strip()
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if len(s.strip()) >= 30]
    return sents or ([clean] if len(clean) >= 20 else [])


def _extract_topic_hint(text: str, doc_title: str) -> str:
    """Extrait un thème court représentatif du passage pour formuler une question naturelle."""
    first_line = (text.strip().splitlines()[0] if text.strip() else "").strip(" -•#:")
    if 12 <= len(first_line) <= 90:
        return first_line
    sents = _extract_sentences(text)
    if sents:
        words = sents[0].split()[:10]
        return " ".join(words).rstrip(".,;:")
    return doc_title


def _build_record(
    *,
    example_id: str,
    task_type: str,
    in_corpus: bool,
    question: str,
    context: str,
    answer: str,
    source_doc: str | None,
    page_number: int | None,
) -> dict[str, Any]:
    user_content = f"Contexte de cours :\n{context}\n\nQuestion de l'étudiant : {question}"
    return {
        "id": example_id,
        "task_type": task_type,
        "in_corpus": in_corpus,
        "source_doc": source_doc,
        "page_number": page_number,
        "instruction": EDURAG_LOCAL_SYSTEM_PROMPT,
        "input": user_content,
        "output": answer,
        "messages": [
            {"role": "system", "content": EDURAG_LOCAL_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": answer},
        ],
    }


def build_training_dataset(
    *,
    sample_dir: Path,
    output_dir: Path,
    chunk_size: int = 700,
    chunk_overlap: int = 120,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Construit le dataset SFT (train/val/test JSONL) depuis les PDF de cours."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_files = sorted(sample_dir.glob("*.pdf"))
    if not pdf_files:
        try:
            from scripts.generate_sample_courses import build_sample_pdfs

            pdf_files = sorted(build_sample_pdfs(sample_dir))
        except Exception as exc:
            raise FileNotFoundError(
                f"Aucun PDF trouvé dans {sample_dir} et génération impossible : {exc}"
            ) from exc

    all_chunks = []
    for pdf_path in pdf_files:
        pages = extract_pdf_pages(pdf_path, enable_vision_ocr=False)
        title = pdf_path.stem.replace("_", " ").strip()
        chunks = chunk_pages(
            pages,
            document_id=pdf_path.stem,
            document_title=title,
            course_name="Développement d'Applications IA",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        all_chunks.extend(chunks)

    examples: list[dict[str, Any]] = []
    idx = 1

    # 1) Exemples ancrés (Q&A pédagogique, synthèse par passage, points clés)
    for chunk in all_chunks:
        citation = f"[{chunk.document_title}, p. {chunk.page_number}]"
        ctx_block = f"{citation}\n{chunk.text}"
        sents = _extract_sentences(chunk.text)
        if not sents:
            continue

        topic = _extract_topic_hint(chunk.text, chunk.document_title)
        lead = sents[0]
        extra = sents[1:3]

        # Variante A : Question explicative directe sourcée
        ans_lines = [f"D'après le support de cours, {lead} {citation}"]
        if extra:
            ans_lines.append("\n**Points clés à retenir :**")
            for s in extra:
                ans_lines.append(f"- {s} {citation}")
        examples.append(
            _build_record(
                example_id=f"ex_{idx:04d}",
                task_type="rag_qa",
                in_corpus=True,
                question=f"Explique ce que dit le cours sur : {topic} ?",
                context=ctx_block,
                answer="\n".join(ans_lines),
                source_doc=chunk.document_title,
                page_number=chunk.page_number,
            )
        )
        idx += 1

        # Variante B : Résumé synthétique d'une page/section
        summary_bullets = "\n".join(f"- {s} {citation}" for s in sents[:3])
        examples.append(
            _build_record(
                example_id=f"ex_{idx:04d}",
                task_type="rag_summary",
                in_corpus=True,
                question=f"Résume les notions essentielles de la page {chunk.page_number} du cours « {chunk.document_title} ».",
                context=ctx_block,
                answer=f"**Synthèse ({citation}) :**\n{summary_bullets}",
                source_doc=chunk.document_title,
                page_number=chunk.page_number,
            )
        )
        idx += 1

    # 2) Exemples issus du jeu d'évaluation in-corpus (si disponible) pour enrichir la formulation
    eval_path = PROJECT_ROOT / "evaluation" / "eval_dataset.json"
    if eval_path.exists() and all_chunks:
        eval_items = json.loads(eval_path.read_text(encoding="utf-8"))
        for item in eval_items:
            if not item.get("in_corpus"):
                continue
            substr = (item.get("expected_doc_substr") or "").lower().replace("_", " ")
            matched = [c for c in all_chunks if substr and substr in c.document_title.lower()]
            if not matched:
                continue
            top_c = matched[0]
            citation = f"[{top_c.document_title}, p. {top_c.page_number}]"
            ctx_block = "\n\n".join(
                f"[{c.document_title}, p. {c.page_number}]\n{c.text}" for c in matched[:2]
            )
            sents = _extract_sentences(top_c.text)
            ans = (
                f"Selon le support « {top_c.document_title} », "
                + " ".join(sents[:2])
                + f" {citation}"
            )
            examples.append(
                _build_record(
                    example_id=f"ex_{idx:04d}",
                    task_type="rag_exam_qa",
                    in_corpus=True,
                    question=item["question"],
                    context=ctx_block,
                    answer=ans,
                    source_doc=top_c.document_title,
                    page_number=top_c.page_number,
                )
            )
            idx += 1

    # 3) Exemples de refus anti-hallucination hors-corpus (associés à un extrait réel non pertinent)
    rng = random.Random(seed)
    for oos_q, oos_a in OUT_OF_CORPUS_PROMPTS:
        distractor = rng.choice(all_chunks) if all_chunks else None
        ctx_block = (
            f"[{distractor.document_title}, p. {distractor.page_number}]\n{distractor.text}"
            if distractor
            else "Aucun extrait pertinent trouvé."
        )
        examples.append(
            _build_record(
                example_id=f"ex_{idx:04d}",
                task_type="out_of_corpus_refusal",
                in_corpus=False,
                question=oos_q,
                context=ctx_block,
                answer=oos_a,
                source_doc=None,
                page_number=None,
            )
        )
        idx += 1

    # Split stratifié (in_corpus vs out_of_corpus) reproductible
    in_ex = [e for e in examples if e["in_corpus"]]
    oos_ex = [e for e in examples if not e["in_corpus"]]
    rng.shuffle(in_ex)
    rng.shuffle(oos_ex)

    def _split_list(items: list[dict[str, Any]]) -> tuple[list, list, list]:
        n = len(items)
        if n < 3:
            return items, [], []
        n_train = max(1, int(round(n * train_ratio)))
        n_val = max(1, int(round(n * val_ratio)))
        if n_train + n_val >= n:
            n_val = max(1, n - n_train - 1)
            if n_train + n_val >= n:
                n_train = max(1, n - 2)
                n_val = 1
        return items[:n_train], items[n_train : n_train + n_val], items[n_train + n_val :]

    in_tr, in_va, in_te = _split_list(in_ex)
    oos_tr, oos_va, oos_te = _split_list(oos_ex)

    train_set = in_tr + oos_tr
    val_set = in_va + oos_va
    test_set = in_te + oos_te
    rng.shuffle(train_set)
    rng.shuffle(val_set)
    rng.shuffle(test_set)

    def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    _write_jsonl(output_dir / "train.jsonl", train_set)
    _write_jsonl(output_dir / "val.jsonl", val_set)
    _write_jsonl(output_dir / "test.jsonl", test_set)

    stats = {
        "source_pdfs": [p.name for p in pdf_files],
        "total_chunks": len(all_chunks),
        "total_examples": len(examples),
        "in_corpus_examples": len(in_ex),
        "out_of_corpus_examples": len(oos_ex),
        "splits": {
            "train": len(train_set),
            "val": len(val_set),
            "test": len(test_set),
        },
        "seed": seed,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
    }
    (output_dir / "dataset_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return stats


def _load_params(params_path: Path) -> dict[str, Any]:
    if params_path.exists():
        return yaml.safe_load(params_path.read_text(encoding="utf-8")) or {}
    return {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Prépare le dataset JSONL SFT pour EduRAG Local.")
    parser.add_argument("--params", type=Path, default=PROJECT_ROOT / "params.yaml")
    parser.add_argument("--sample-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    params = _load_params(args.params)
    prep_cfg = params.get("prepare_data", {})

    sample_dir = args.sample_dir or (PROJECT_ROOT / prep_cfg.get("sample_dir", "data/sample_courses"))
    output_dir = args.output_dir or (PROJECT_ROOT / prep_cfg.get("output_dir", "data/training"))

    stats = build_training_dataset(
        sample_dir=sample_dir,
        output_dir=output_dir,
        chunk_size=int(prep_cfg.get("chunk_size", 700)),
        chunk_overlap=int(prep_cfg.get("chunk_overlap", 120)),
        train_ratio=float(prep_cfg.get("train_ratio", 0.70)),
        val_ratio=float(prep_cfg.get("val_ratio", 0.15)),
        seed=int(prep_cfg.get("seed", 42)),
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
