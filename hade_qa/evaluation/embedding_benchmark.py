from pathlib import Path
from time import perf_counter
from typing import Any

from hade_qa.chunking.chunker import chunk_file
from hade_qa.embeddings.embedding import EmbeddingProvider, cosine
from hade_qa.evaluation.dataset import EvaluationCase
from hade_qa.evaluation.metrics import (
    file_level_recall,
    reciprocal_rank,
)
from hade_qa.parsing.parser import parse_file
from hade_qa.parsing.scanner import scan_repository
from hade_qa.config import HadeQAConfig


def benchmark_provider(
    provider: EmbeddingProvider,
    cases: list[EvaluationCase],
    dataset_directory: Path,
    k: int = 5,
) -> dict[str, Any]:
    corpora: dict[str, tuple[list[str], list[Any]]] = {}
    config = HadeQAConfig()
    for case in cases:
        repository = Path(case.repository)
        if not repository.is_absolute():
            repository = dataset_directory / repository
        root = repository.resolve()
        key = str(root)
        if key in corpora:
            continue
        paths, _ = scan_repository(root, config)
        chunks = []
        for path in paths:
            parsed = parse_file(path, root)
            chunks.extend(chunk_file(parsed, case.project_id))
        texts = [
            f"{chunk.file_path}\n{chunk.symbol or ''}\n{chunk.content}"
            for chunk in chunks
        ]
        corpora[key] = (texts, chunks)

    encode_started = perf_counter()
    corpus_vectors = {
        key: provider.encode(texts)
        for key, (texts, _) in corpora.items()
    }
    embedding_seconds = perf_counter() - encode_started

    query_seconds = 0.0
    recalls: list[float] = []
    reciprocal_ranks: list[float] = []
    for case in cases:
        repository = Path(case.repository)
        if not repository.is_absolute():
            repository = dataset_directory / repository
        key = str(repository.resolve())
        query_started = perf_counter()
        query_vector = provider.encode([case.question])[0]
        query_seconds += perf_counter() - query_started
        _, chunks = corpora[key]
        vectors = corpus_vectors[key]
        scores = sorted(
            (
                (index, cosine(query_vector, vector))
                for index, vector in enumerate(vectors)
            ),
            key=lambda result: result[1],
            reverse=True,
        )
        ranked_files = list(dict.fromkeys(
            chunks[index].file_path for index, _ in scores
        ))
        top_files = ranked_files[:k]
        relevant = set(case.expected_evidence_files)
        recalls.append(file_level_recall(relevant, top_files))
        reciprocal_ranks.append(reciprocal_rank(relevant, ranked_files))

    count = len(cases)
    document_count = sum(len(chunks) for _, chunks in corpora.values())
    return {
        "backend": provider.backend,
        "model": provider.model_name if provider.backend != "hashed" else None,
        "repositories": len(corpora),
        "documents": document_count,
        "questions": count,
        "embedding_seconds": embedding_seconds,
        "documents_per_second": document_count / max(embedding_seconds, 1e-9),
        "query_seconds": query_seconds,
        "mean_query_seconds": query_seconds / max(count, 1),
        "mean_file_recall_at_k": sum(recalls) / max(count, 1),
        "mean_mrr": sum(reciprocal_ranks) / max(count, 1),
        "k": k,
    }
