from hade_qa.models import RetrievedChunk
import os
import logging

logger = logging.getLogger(__name__)


def cross_encoder_rerank(query: str, results: list[RetrievedChunk], limit: int = 12) -> list[RetrievedChunk]:
    if os.getenv("HADE_QA_USE_CROSS_ENCODER", "0") != "1":
        return mmr(results, limit=limit)
    try:
        from sentence_transformers import CrossEncoder
        model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        scores = model.predict([(query, item.chunk.content) for item in results])
        ranked = sorted(zip(results, scores), key=lambda pair: float(pair[1]), reverse=True)
        for item, score in ranked:
            item.score = float(score)
            item.sources["cross_encoder"] = float(score)
        return [item for item, _ in ranked[:limit]]
    except Exception:
        logger.exception("Cross-encoder reranking failed; using MMR fallback")
        return mmr(results, limit=limit)


def mmr(results: list[RetrievedChunk], limit: int = 12, lambda_mult: float = 0.7) -> list[RetrievedChunk]:
    if len(results) <= limit:
        return results
    selected: list[RetrievedChunk] = []
    remaining = list(results)
    while remaining and len(selected) < limit:
        if not selected:
            selected.append(remaining.pop(0))
            continue
        # Lexical redundancy is used when a cross-encoder is unavailable.
        def score(item: RetrievedChunk) -> float:
            redundancy = max(
                overlap(item.chunk.content.lower(), chosen.chunk.content.lower())
                for chosen in selected
            )
            return lambda_mult * item.score - (1 - lambda_mult) * redundancy

        best = max(remaining, key=score)
        remaining.remove(best)
        selected.append(best)
    return selected


def overlap(left: str, right: str) -> float:
    left_terms = set(left.split())
    right_terms = set(right.split())
    if not left_terms or not right_terms:
        return 0.0
    return len(left_terms & right_terms) / len(left_terms | right_terms)
