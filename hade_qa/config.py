from dataclasses import dataclass, field
from pathlib import Path
import os


DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


@dataclass(slots=True)
class HadeQAConfig:
    embedding_model: str = "jinaai/jina-embeddings-v2-base-code"
    gemini_model: str = DEFAULT_GEMINI_MODEL
    chroma_dir: Path = Path(".hade_qa/chroma")
    use_pretrained_embeddings: bool = False
    max_files: int = 10_000
    max_file_size_bytes: int = 2 * 1024 * 1024
    max_repo_size_bytes: int = 500 * 1024 * 1024
    context_tokens: int = 6_000
    graph_depth: int = 2
    graph_limit: int = 20
    bm25_k: int = 30
    dense_k: int = 30
    rrf_k: int = 60
    rerank_limit: int = 12
    excluded_dirs: tuple[str, ...] = field(default_factory=lambda: (
        ".git", "node_modules", "dist", "build", "coverage", ".venv", "venv",
        "__pycache__", ".idea", ".vscode", ".hade_qa", ".pytest_cache",
        ".mypy_cache", ".ruff_cache", "target", "bin", "obj",
    ))

    @classmethod
    def from_env(cls) -> "HadeQAConfig":
        def int_env(name: str, default: int) -> int:
            return int(os.getenv(name, str(default)))

        return cls(
            embedding_model=os.getenv(
                "HADE_QA_EMBEDDING_MODEL",
                "jinaai/jina-embeddings-v2-base-code",
            ),
            gemini_model=os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
            chroma_dir=Path(os.getenv("HADE_QA_CHROMA_DIR", ".hade_qa/chroma")),
            use_pretrained_embeddings=os.getenv(
                "HADE_QA_USE_SENTENCE_TRANSFORMERS", "0"
            ).strip().lower() in {"1", "true", "yes"},
            max_files=int_env("HADE_QA_MAX_FILES", 10_000),
            max_file_size_bytes=int_env("HADE_QA_MAX_FILE_SIZE_MB", 2) * 1024 * 1024,
            max_repo_size_bytes=int_env("HADE_QA_MAX_REPO_SIZE_MB", 500) * 1024 * 1024,
            context_tokens=int_env("HADE_QA_CONTEXT_TOKENS", 6_000),
        )
