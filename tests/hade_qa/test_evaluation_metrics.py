from pathlib import Path

import pytest

from hade_qa.embeddings.embedding import EmbeddingProvider
from hade_qa.evaluation.dataset import load_dataset
from hade_qa.evaluation.embedding_benchmark import benchmark_provider
from hade_qa.evaluation.metrics import (
    dependency_chain_recall,
    file_level_recall,
    line_range_recall,
    ndcg,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_file_metrics_normalize_paths_and_deduplicate():
    relevant = {"src\\auth.py"}
    retrieved = ["./src/auth.py", "src/auth.py", "src/other.py"]
    assert precision_at_k(relevant, retrieved, 2) == 0.5
    assert recall_at_k(relevant, retrieved, 2) == 1.0
    assert file_level_recall(relevant, retrieved) == 1.0
    assert reciprocal_rank(relevant, retrieved) == 1.0
    assert ndcg(relevant, retrieved, 2) == 1.0
    assert precision_at_k({"only.py"}, ["only.py"], 5) == 1.0


def test_line_range_recall_requires_same_file_and_overlapping_lines():
    expected = [
        {"file_path": "app.py", "start_line": 10, "end_line": 12},
        {"file_path": "auth.py", "start_line": 2, "end_line": 4},
    ]
    retrieved = [
        {"file_path": "app.py", "start_line": 12, "end_line": 15},
        {"file_path": "other.py", "start_line": 2, "end_line": 4},
    ]
    assert line_range_recall(expected, retrieved) == 0.5
    assert line_range_recall([], retrieved) == 0.0


def test_dependency_chain_recall_checks_retrieved_chain_edges():
    edges = [("app.py", "auth.py"), ("auth.py", "db.py")]
    expected = [["app.py", "auth.py", "db.py"], ["app.py", "missing.py"]]
    assert dependency_chain_recall(
        expected, ["app.py", "auth.py", "db.py"], edges
    ) == 0.5
    assert dependency_chain_recall([], [], []) is None


def test_metrics_reject_nonpositive_k():
    with pytest.raises(ValueError):
        precision_at_k({"a.py"}, ["a.py"], 0)


def test_fallback_embedding_benchmark_uses_seeded_cases():
    root = Path(__file__).resolve().parents[2]
    dataset_path = root / "examples" / "evaluation_dataset.json"
    result = benchmark_provider(
        EmbeddingProvider(use_pretrained=False),
        load_dataset(dataset_path),
        dataset_path.parent,
        k=5,
    )
    assert result["backend"] == "hashed"
    assert result["documents"] == 3
    assert result["questions"] == 3
    assert 0.0 <= result["mean_file_recall_at_k"] <= 1.0
