from pydantic import BaseModel, Field
from typing import Literal


class IndexRequest(BaseModel):
    repository_path: str = Field(min_length=1)
    project_id: str = Field(min_length=1)


class IndexStatus(BaseModel):
    project_id: str
    indexed_files: int
    indexed_chunks: int
    changed_files: int
    removed_files: int
    elapsed_seconds: float
    errors: list[str] = Field(default_factory=list)


class Citation(BaseModel):
    file_path: str
    start_line: int
    end_line: int
    snippet: str


class Evidence(BaseModel):
    citation: Citation
    score: float
    symbol: str | None = None


class QuestionRequest(BaseModel):
    project_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    conversation_history: list[dict] = Field(default_factory=list)


class AnswerResponse(BaseModel):
    answer: str
    citations: list[Citation]
    evidence: list[Evidence]
    intent: Literal["locate", "explain", "trace", "modify"]
    validation_status: Literal["supported", "unsupported", "partial", "insufficient"]
    abstained: bool
    unsupported_claims: list[str] = Field(default_factory=list)
    citation_errors: list[str] = Field(default_factory=list)
    repaired: bool = False
