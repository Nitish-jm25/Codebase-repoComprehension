from hade_qa.models import Chunk, RetrievedChunk
from hade_qa.embeddings.embedding import cosine


def reciprocal_rank_fusion(
    bm25_hits: list[tuple[int, float]],
    dense_hits: list[tuple[int, float]],
    chunks: list[Chunk],
    rrf_k: int = 60,
) -> list[RetrievedChunk]:
    ranks: dict[int, dict[str, float]] = {}
    for rank, (index, _) in enumerate(bm25_hits, 1):
        ranks.setdefault(index, {})["bm25"] = 1.0 / (rrf_k + rank)
    for rank, (index, _) in enumerate(dense_hits, 1):
        ranks.setdefault(index, {})["dense"] = 1.0 / (rrf_k + rank)
    results = []
    for index, sources in ranks.items():
        results.append(RetrievedChunk(chunks[index], sum(sources.values()), sources))
    return sorted(results, key=lambda result: result.score, reverse=True)


def dense_search(query_vector: list[float], vectors: list[list[float]], limit: int = 30) -> list[tuple[int, float]]:
    ranked = [(index, cosine(query_vector, vector)) for index, vector in enumerate(vectors)]
    return sorted(ranked, key=lambda item: item[1], reverse=True)[:limit]
