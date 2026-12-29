"""Export et création du modèle pédagogique local `edurag-local` dans Ollama.

Permet de :
1. Générer/mettre à jour `models/Modelfile` à partir du modèle léger `qwen2.5:1.5b`
   (ou d'un fichier GGUF fusionné / adaptateur LoRA si disponible) avec le prompt système
   pédagogique anti-hallucination d'EduRAG.
2. Enregistrer le modèle dans Ollama via `ollama create edurag-local -f models/Modelfile`.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELFILE = PROJECT_ROOT / "models" / "Modelfile"
DEFAULT_ADAPTER_DIR = PROJECT_ROOT / "models" / "edurag-qwen2.5-1.5b-lora"


def render_modelfile(
    *,
    base_model: str = "qwen2.5:1.5b",
    adapter_path: Path | None = None,
    temperature: float = 0.15,
    num_ctx: int = 4096,
) -> str:
    """Construit le contenu d'un Ollama Modelfile pour EduRAG Local."""
    adapter_line = ""
    if adapter_path and adapter_path.exists() and (adapter_path / "adapter_model.safetensors").exists():
        adapter_line = f"ADAPTER {adapter_path.as_posix()}\n"

    return (
        f"# EduRAG Local — Qwen2.5-1.5B-Instruct spécialisé RAG Pédagogique Anti-Hallucination\n"
        f"FROM {base_model}\n"
        f"{adapter_line}\n"
        f"PARAMETER temperature {temperature}\n"
        f"PARAMETER top_p 0.9\n"
        f"PARAMETER num_ctx {num_ctx}\n"
        f"PARAMETER repeat_penalty 1.1\n\n"
        'SYSTEM """\n'
        "Tu es EduRAG Local, un assistant pédagogique universitaire rigoureux ancré strictement "
        "dans les extraits de cours PDF fournis par l'étudiant.\n"
        "Règles impératives :\n"
        "1. Réponds dans la même langue que la question (français par défaut), de façon claire, "
        "structurée et pédagogique (formules LaTeX $...$ / $$...$$, points clés en gras).\n"
        "2. Appuie chaque affirmation factuelle sur les extraits fournis et cite la source exacte "
        "au format [Titre du document, p. X].\n"
        "3. ZÉRO HALLUCINATION : si la notion demandée n'apparaît pas dans les extraits fournis, "
        "refuse clairement en indiquant qu'elle est absente des supports de cours.\n"
        '"""\n'
    )


def export_to_ollama(
    *,
    model_name: str = "edurag-local",
    base_model: str = "qwen2.5:1.5b",
    modelfile_path: Path = DEFAULT_MODELFILE,
    adapter_dir: Path | None = DEFAULT_ADAPTER_DIR,
    dry_run: bool = False,
) -> dict:
    modelfile_path.parent.mkdir(parents=True, exist_ok=True)
    content = render_modelfile(base_model=base_model, adapter_path=adapter_dir)
    modelfile_path.write_text(content, encoding="utf-8")

    result = {
        "model_name": model_name,
        "base_model": base_model,
        "modelfile": str(modelfile_path),
        "ollama_installed": shutil.which("ollama") is not None,
        "created": False,
        "command": f"ollama create {model_name} -f {modelfile_path}",
    }

    if dry_run:
        return result

    if not result["ollama_installed"]:
        result["message"] = (
            "CLI `ollama` introuvable dans le PATH. Installez Ollama (https://ollama.com), "
            f"puis exécutez : ollama pull {base_model} && ollama create {model_name} -f {modelfile_path}"
        )
        return result

    proc = subprocess.run(
        ["ollama", "create", model_name, "-f", str(modelfile_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    result["returncode"] = proc.returncode
    result["stdout"] = proc.stdout.strip()
    result["stderr"] = proc.stderr.strip()
    result["created"] = proc.returncode == 0
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Exporte le modèle pédagogique EduRAG dans Ollama.")
    parser.add_argument("--model-name", default="edurag-local")
    parser.add_argument("--base-model", default="qwen2.5:1.5b")
    parser.add_argument("--modelfile", type=Path, default=DEFAULT_MODELFILE)
    parser.add_argument("--adapter-dir", type=Path, default=DEFAULT_ADAPTER_DIR)
    parser.add_argument("--dry-run", action="store_true", help="Génère uniquement models/Modelfile.")
    args = parser.parse_args()

    res = export_to_ollama(
        model_name=args.model_name,
        base_model=args.base_model,
        modelfile_path=args.modelfile,
        adapter_dir=args.adapter_dir,
        dry_run=args.dry_run,
    )
    import json

    print(json.dumps(res, indent=2, ensure_ascii=False))
    if not args.dry_run and res.get("ollama_installed") and not res.get("created"):
        sys.exit(1)


if __name__ == "__main__":
    main()
