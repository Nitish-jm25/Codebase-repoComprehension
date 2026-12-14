import builtins
from pathlib import Path

import pytest
from hade_qa.config import HadeQAConfig
from hade_qa.embeddings.embedding import EmbeddingProvider
from hade_qa.models import Chunk, GraphEdge, RetrievedChunk
from hade_qa.pipeline import HadeQA, ProjectIndex
from hade_qa.reranking.reranker import cross_encoder_rerank, mmr
from hade_qa.validation.citations import (
    citation_is_valid,
    citation_precision,
    citation_recall,
    citation_validation_errors,
)
from hade_qa.validation.claim_validator import validate_claims


def make_chunk(path: str, content: str, start: int = 1, end: int = 5) -> Chunk:
    return Chunk(
        chunk_id=f"{path}:{start}",
        project_id="p",
        file_path=path,
        language="python",
        content=content,
        content_hash="hash",
        start_line=start,
        end_line=end,
    )


def test_hashed_embedding_is_deterministic_and_normalized():
    provider = EmbeddingProvider(use_pretrained=False)
    first = provider.encode(["def login(user): return authenticate(user)"])[0]
    second = provider.encode(["def login(user): return authenticate(user)"])[0]
    assert provider.backend == "hashed"
    assert first == second
    assert sum(value * value for value in first) ** 0.5 == pytest.approx(1.0)


def test_pretrained_embedding_load_failure_is_explicit(monkeypatch):
    original_import = builtins.__import__

    def failing_import(name, *args, **kwargs):
        if name == "sentence_transformers":
            raise ImportError("model dependency unavailable")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", failing_import)
    with pytest.raises(RuntimeError, match="Could not load pretrained embedding"):
        EmbeddingProvider(use_pretrained=True)


def test_mmr_and_cross_encoder_fallback(monkeypatch):
    results = [
        RetrievedChunk(make_chunk("a.py", "alpha beta gamma"), 1.0),
        RetrievedChunk(make_chunk("b.py", "alpha beta delta"), 0.9),
        RetrievedChunk(make_chunk("c.py", "unrelated symbols here"), 0.8),
    ]
    diverse = mmr(results, limit=2)
    assert diverse[0].chunk.file_path == "a.py"
    assert diverse[1].chunk.file_path == "c.py"
    monkeypatch.setenv("HADE_QA_USE_CROSS_ENCODER", "0")
    assert cross_encoder_rerank("alpha", results, limit=2) == diverse


def test_intent_conditioned_graph_expansion(tmp_path: Path):
    pipeline = HadeQA(config=HadeQAConfig(chroma_dir=tmp_path / "chroma"))
    source = make_chunk("app.py", "def login(): return authenticate()")
    target = make_chunk("auth.py", "def authenticate(): return True")
    index = ProjectIndex("p")
    index.chunks = [source, target]
    index.graph = [
        GraphEdge("app.py", "auth.py", "imports", "app.py", 1, "from auth import authenticate")
    ]

    trace = pipeline._expand_graph([RetrievedChunk(source, 1.0)], index, "trace")
    modify = pipeline._expand_graph([RetrievedChunk(target, 1.0)], index, "modify")
    assert [item.chunk.file_path for item in trace] == ["app.py", "auth.py"]
    assert [item.chunk.file_path for item in modify] == ["auth.py", "app.py"]


def test_citation_validation_checks_file_and_line_range():
    evidence = [
        RetrievedChunk(make_chunk("src/auth.py", "def login(): return authenticate()", 10, 14), 1.0)
    ]
    valid_answer = "Login is defined here [src/auth.py:10-14]."
    invalid_answer = "Login is defined here [src/auth.py:1-4]."
    assert citation_is_valid("src\\auth.py", 12, 14, evidence)
    assert not citation_is_valid("src/auth.py", 14, 12, evidence)
    assert citation_precision(valid_answer, evidence) == 1.0
    assert citation_precision(invalid_answer, evidence) == 0.0
    assert citation_recall(valid_answer, evidence) == 1.0
    assert citation_recall("No citation.", evidence) == 0.0
    assert citation_validation_errors(valid_answer, evidence) == []
    assert citation_validation_errors(invalid_answer, evidence)
    assert citation_validation_errors(
        "I cannot answer this from the available repository evidence.", evidence
    ) == []


def test_every_factual_sentence_requires_an_evidence_citation():
    evidence = [
        RetrievedChunk(make_chunk("auth.py", "def login(): return authenticate()", 10, 14), 1.0)
    ]
    answer = (
        "The login function is defined here [auth.py:10-14]. "
        "It also sends data to an external server."
    )
    errors = citation_validation_errors(answer, evidence)
    assert len(errors) == 1
    assert "lacks a citation" in errors[0]


def test_claim_validation_distinguishes_supported_and_unsupported():
    evidence = [
        RetrievedChunk(make_chunk("auth.py", "def authenticate(user): return bool(user)"), 1.0)
    ]
    supported = validate_claims(
        "The authenticate function checks whether the user is valid.", evidence
    )
    unsupported = validate_claims(
        "The moon controls all database credentials.", evidence
    )
    assert supported.status == "supported"
    assert unsupported.status in {"partial", "unsupported"}
