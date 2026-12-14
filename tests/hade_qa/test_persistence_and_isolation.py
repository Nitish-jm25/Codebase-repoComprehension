import json
from pathlib import Path
import subprocess
import sys

import pytest

from hade_qa.config import HadeQAConfig
from hade_qa.embeddings.embedding import hashed_embedding
from hade_qa.generation.generator import MockGenerator
from hade_qa.pipeline import HadeQA, KeyLookupError
from hade_qa.retrieval.vector_store import ChromaVectorStore
from hade_qa.schemas import QuestionRequest


class CountingEmbedding:
    backend = "test-hash"
    model_name = "test"

    def __init__(self):
        self.calls: list[list[str]] = []

    def encode(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(texts)
        return [hashed_embedding(text) for text in texts]


def make_pipeline(store: Path) -> HadeQA:
    return HadeQA(
        config=HadeQAConfig(chroma_dir=store),
        generator=MockGenerator(),
    )


def test_persistence_after_pipeline_restart(tmp_path: Path):
    repository = tmp_path / "repo"
    repository.mkdir()
    (repository / "auth.py").write_text(
        "def authenticate(user):\n    return bool(user)\n",
        encoding="utf-8",
    )
    (repository / "app.py").write_text(
        "from auth import authenticate\n\n"
        "def login(user):\n    return authenticate(user)\n",
        encoding="utf-8",
    )
    store = tmp_path / "chroma"

    first = make_pipeline(store)
    status = first.index_repository(str(repository), "persisted")
    assert status.indexed_chunks == 2

    child_script = """
import json
import sys
from pathlib import Path
from hade_qa.config import HadeQAConfig
from hade_qa.generation.generator import MockGenerator
from hade_qa.pipeline import HadeQA
from hade_qa.schemas import QuestionRequest

pipeline = HadeQA(
    config=HadeQAConfig(chroma_dir=Path(sys.argv[1])),
    generator=MockGenerator(),
)
status = pipeline.get_status("persisted")
answer = pipeline.ask(QuestionRequest(
    project_id="persisted",
    question="Where is authenticate implemented?",
))
print(json.dumps({
    "indexed_chunks": status.indexed_chunks,
    "paths": [citation.file_path for citation in answer.citations],
    "graph": [(edge.source, edge.target) for edge in pipeline.projects["persisted"].graph],
}))
"""
    restarted_process = subprocess.run(
        [sys.executable, "-c", child_script, str(store)],
        check=True,
        capture_output=True,
        text=True,
        timeout=90,
    )
    restored = json.loads(restarted_process.stdout.strip().splitlines()[-1])

    assert restored["indexed_chunks"] == status.indexed_chunks
    assert restored["paths"][0] == "auth.py"
    assert ("app.py", "auth.py") in [tuple(edge) for edge in restored["graph"]]


def test_project_collections_are_isolated(tmp_path: Path):
    repo_a = tmp_path / "repo-a"
    repo_b = tmp_path / "repo-b"
    repo_a.mkdir()
    repo_b.mkdir()
    (repo_a / "app.py").write_text("def alpha_secret():\n    return 'alpha'\n", encoding="utf-8")
    (repo_b / "app.py").write_text("def beta_secret():\n    return 'beta'\n", encoding="utf-8")
    pipeline = make_pipeline(tmp_path / "chroma")

    pipeline.index_repository(str(repo_a), "project-a")
    pipeline.index_repository(str(repo_b), "project-b")
    restarted = make_pipeline(tmp_path / "chroma")

    chunks_a = restarted._load_project("project-a").chunks
    chunks_b = restarted._load_project("project-b").chunks
    assert any("alpha_secret" in chunk.content for chunk in chunks_a)
    assert all("beta_secret" not in chunk.content for chunk in chunks_a)
    assert any("beta_secret" in chunk.content for chunk in chunks_b)
    assert all("alpha_secret" not in chunk.content for chunk in chunks_b)


def test_unchanged_files_are_not_reembedded(tmp_path: Path):
    repository = tmp_path / "repo"
    repository.mkdir()
    source = repository / "module.py"
    source.write_text("def first():\n    return 1\n", encoding="utf-8")
    pipeline = make_pipeline(tmp_path / "chroma")
    counter = CountingEmbedding()
    pipeline.embedding = counter

    pipeline.index_repository(str(repository), "incremental")
    first_call_count = len(counter.calls)
    assert first_call_count == 1

    unchanged = pipeline.index_repository(str(repository), "incremental")
    assert unchanged.changed_files == 0
    assert len(counter.calls) == first_call_count

    source.write_text("def second():\n    return 2\n", encoding="utf-8")
    changed = pipeline.index_repository(str(repository), "incremental")
    assert changed.changed_files == 1
    assert len(counter.calls) == first_call_count + 1
    assert "second" in pipeline._load_project("incremental").chunks[0].content

    replacement = CountingEmbedding()
    replacement.backend = "alternate-hash"
    pipeline.embedding = replacement
    reembedded = pipeline.index_repository(str(repository), "incremental")
    assert reembedded.changed_files == 1
    assert len(replacement.calls) == 1


def test_empty_index_abstains_and_unknown_project_fails(tmp_path: Path):
    empty_repo = tmp_path / "empty"
    empty_repo.mkdir()
    pipeline = make_pipeline(tmp_path / "chroma")
    pipeline.index_repository(str(empty_repo), "empty-project")

    response = pipeline.ask(QuestionRequest(
        project_id="empty-project",
        question="Where is authentication?",
    ))
    assert response.abstained
    assert response.validation_status == "insufficient"
    with pytest.raises(KeyLookupError):
        pipeline.ask(QuestionRequest(
            project_id="missing",
            question="Where is authentication?",
        ))


def test_vector_store_rejects_mismatched_upsert_inputs(tmp_path: Path):
    store = ChromaVectorStore(tmp_path / "chroma")
    with pytest.raises(ValueError, match="equal lengths"):
        store.upsert(
            ["id"],
            [],
            ["content"],
            [{"project_id": "project"}],
            project_id="project",
        )
