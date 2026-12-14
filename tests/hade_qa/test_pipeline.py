from pathlib import Path

import pytest

from hade_qa.pipeline import HadeQA
from hade_qa.config import DEFAULT_GEMINI_MODEL, HadeQAConfig
from hade_qa.schemas import IndexRequest, QuestionRequest
from hade_qa.generation.generator import GeminiGenerator, MockGenerator
from hade_qa.service import HadeQAService


class ScriptedGenerator:
    def __init__(self, answers: list[str]):
        self.answers = answers
        self.calls: list[str] = []

    def generate(
        self,
        question: str,
        evidence: str,
        intent: str,
        repair_instructions: str = "",
    ) -> str:
        self.calls.append(repair_instructions)
        return self.answers.pop(0)


def test_gemini_model_default_and_environment_override(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    assert HadeQAConfig.from_env().gemini_model == DEFAULT_GEMINI_MODEL
    assert GeminiGenerator(api_key="placeholder").model_name == DEFAULT_GEMINI_MODEL

    monkeypatch.setenv("GEMINI_MODEL", "custom-model")
    assert HadeQAConfig.from_env().gemini_model == "custom-model"
    assert GeminiGenerator(api_key="placeholder").model_name == "custom-model"


def test_index_incremental_and_query(tmp_path: Path):
    repository = tmp_path / "repo"
    repository.mkdir()
    source = repository / "app.py"
    source.write_text(
        "def login(username):\n"
        "    return authenticate(username)\n",
        encoding="utf-8",
    )
    pipeline = HadeQA(
        config=HadeQAConfig(chroma_dir=tmp_path / "vector-store"),
        generator=MockGenerator(),
    )
    first = pipeline.index_repository(str(repository), "project-a")
    assert first.indexed_files == 1
    assert first.indexed_chunks >= 1

    second = pipeline.index_repository(str(repository), "project-a")
    assert second.changed_files == 0

    response = pipeline.ask(QuestionRequest(
        project_id="project-a",
        question="Where is login implemented?",
    ))
    assert response.citations
    assert response.citations[0].file_path == "app.py"
    assert not response.abstained


def test_pipeline_attempts_one_repair_then_returns_supported_answer(tmp_path: Path):
    repository = tmp_path / "repo"
    repository.mkdir()
    (repository / "auth.py").write_text(
        "def login(user):\n    return authenticate(user)\n",
        encoding="utf-8",
    )
    scripted = ScriptedGenerator([
        "The moon controls all database credentials.",
        "The login function calls authenticate(user) [auth.py:1-2].",
    ])
    pipeline = HadeQA(
        config=HadeQAConfig(chroma_dir=tmp_path / "chroma"),
        generator=scripted,
    )
    pipeline.index_repository(str(repository), "repair")

    response = pipeline.ask(QuestionRequest(
        project_id="repair",
        question="Where is the login function?",
    ))

    assert response.repaired
    assert response.validation_status == "supported"
    assert not response.abstained
    assert not response.citation_errors
    assert len(scripted.calls) == 2
    assert scripted.calls[0] == ""
    assert scripted.calls[1]


def test_pipeline_abstains_after_unsupported_repair(tmp_path: Path):
    repository = tmp_path / "repo"
    repository.mkdir()
    (repository / "auth.py").write_text(
        "def login(user):\n    return authenticate(user)\n",
        encoding="utf-8",
    )
    scripted = ScriptedGenerator([
        "The moon controls all database credentials.",
        "The planets determine every network password.",
    ])
    pipeline = HadeQA(
        config=HadeQAConfig(chroma_dir=tmp_path / "chroma"),
        generator=scripted,
    )
    pipeline.index_repository(str(repository), "abstain")

    response = pipeline.ask(QuestionRequest(
        project_id="abstain",
        question="Where is the login function?",
    ))

    assert response.repaired
    assert response.abstained
    assert response.validation_status == "insufficient"
    assert len(scripted.calls) == 2


def test_pipeline_repairs_invalid_citation_before_returning_answer(tmp_path: Path):
    repository = tmp_path / "repo"
    repository.mkdir()
    (repository / "auth.py").write_text(
        "def login(user):\n    return authenticate(user)\n",
        encoding="utf-8",
    )
    scripted = ScriptedGenerator([
        "The login function calls authenticate(user) [auth.py:90-91].",
        "The login function calls authenticate(user) [auth.py:1-2].",
    ])
    pipeline = HadeQA(
        config=HadeQAConfig(chroma_dir=tmp_path / "chroma"),
        generator=scripted,
    )
    pipeline.index_repository(str(repository), "citation-repair")

    response = pipeline.ask(QuestionRequest(
        project_id="citation-repair",
        question="Where is the login function?",
    ))

    assert response.repaired
    assert not response.abstained
    assert response.validation_status == "supported"
    assert response.citation_errors == []
    assert len(scripted.calls) == 2
    assert "outside retrieved evidence" in scripted.calls[1]


def test_backend_service_contract_and_invalid_requests(tmp_path: Path):
    repository = tmp_path / "repo"
    repository.mkdir()
    (repository / "service.py").write_text(
        "def answer():\n    return 'ready'\n",
        encoding="utf-8",
    )
    pipeline = HadeQA(
        config=HadeQAConfig(chroma_dir=tmp_path / "chroma"),
        generator=MockGenerator(),
    )
    service = HadeQAService(pipeline)
    status = service.index_repository(IndexRequest(
        repository_path=str(repository),
        project_id="backend",
    ))
    response = service.ask(QuestionRequest(
        project_id="backend",
        question="Where is answer defined?",
    ))

    assert status.indexed_files == 1
    assert service.indexing_status("backend").indexed_chunks == status.indexed_chunks
    assert response.citations[0].file_path == "service.py"
    with pytest.raises(ValueError):
        IndexRequest(repository_path="", project_id="backend")
    with pytest.raises(ValueError):
        QuestionRequest(project_id="backend", question="")
