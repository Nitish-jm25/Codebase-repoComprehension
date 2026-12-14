import math
from typing import Iterable

from hade_qa.path_utils import normalize_repository_path


normalize_path = normalize_repository_path


def unique_paths(paths: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for path in paths:
        normalized = normalize_path(path)
        if normalized not in seen:
            seen.add(normalized)
            unique.append(path)
    return unique


def precision_at_k(relevant: set[str], retrieved: list[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    top = {normalize_path(path) for path in unique_paths(retrieved)[:k]}
    normalized_relevant = {normalize_path(path) for path in relevant}
    return len(top & normalized_relevant) / max(1, min(k, len(top)))


def recall_at_k(relevant: set[str], retrieved: list[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    top = {normalize_path(path) for path in unique_paths(retrieved)[:k]}
    normalized_relevant = {normalize_path(path) for path in relevant}
    return len(top & normalized_relevant) / max(1, len(normalized_relevant))


def file_level_recall(relevant_files: set[str], retrieved_files: list[str]) -> float:
    relevant = {normalize_path(path) for path in relevant_files}
    retrieved = {normalize_path(path) for path in unique_paths(retrieved_files)}
    return len(relevant & retrieved) / max(1, len(relevant))


def reciprocal_rank(relevant: set[str], retrieved: list[str]) -> float:
    normalized_relevant = {normalize_path(path) for path in relevant}
    for rank, item in enumerate(unique_paths(retrieved), 1):
        if normalize_path(item) in normalized_relevant:
            return 1.0 / rank
    return 0.0


def ndcg(relevant: set[str], retrieved: list[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    normalized_relevant = {normalize_path(path) for path in relevant}
    normalized_retrieved = [
        normalize_path(path) for path in unique_paths(retrieved)
    ]
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, item in enumerate(normalized_retrieved[:k], 1)
        if item in normalized_relevant
    )
    ideal = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, min(k, len(normalized_relevant)) + 1)
    )
    return dcg / ideal if ideal else 0.0


def line_range_recall(
    expected_ranges: list[dict[str, int | str]],
    retrieved_ranges: list[dict[str, int | str]],
) -> float:
    if not expected_ranges:
        return 0.0
    matched = 0
    for expected in expected_ranges:
        expected_path = normalize_path(str(expected["file_path"]))
        expected_start = int(expected["start_line"])
        expected_end = int(expected["end_line"])
        if any(
            normalize_path(str(actual["file_path"])) == expected_path
            and int(actual["start_line"]) <= expected_end
            and int(actual["end_line"]) >= expected_start
            for actual in retrieved_ranges
        ):
            matched += 1
    return matched / len(expected_ranges)


def dependency_chain_recall(
    expected_chains: list[list[str]],
    retrieved_files: list[str],
    graph_edges: Iterable[tuple[str, str]],
) -> float | None:
    """Fraction of expected file chains fully retrieved and present in the graph."""
    if not expected_chains:
        return None
    retrieved = set(unique_paths(retrieved_files))
    edges = {
        (normalize_path(source), normalize_path(target))
        for source, target in graph_edges
    }
    recovered = 0
    for chain in expected_chains:
        normalized_chain = [normalize_path(path) for path in chain]
        if not normalized_chain:
            continue
        if len(normalized_chain) == 1:
            recovered += int(normalized_chain[0] in retrieved)
            continue
        expected_edges = list(zip(normalized_chain, normalized_chain[1:]))
        if all(
            source in retrieved and target in retrieved and (source, target) in edges
            for source, target in expected_edges
        ):
            recovered += 1
    return recovered / len(expected_chains)
