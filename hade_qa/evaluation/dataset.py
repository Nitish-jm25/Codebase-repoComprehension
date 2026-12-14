from pathlib import Path
import json
from pydantic import BaseModel, Field, model_validator


class ExpectedLineRange(BaseModel):
    file_path: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)

    @model_validator(mode="after")
    def end_not_before_start(self) -> "ExpectedLineRange":
        if self.end_line < self.start_line:
            raise ValueError("end_line must be greater than or equal to start_line")
        return self


class EvaluationCase(BaseModel):
    repository: str
    question: str
    project_id: str
    expected_evidence_files: list[str] = Field(default_factory=list)
    expected_line_ranges: list[ExpectedLineRange] = Field(default_factory=list)
    expected_dependency_chains: list[list[str]] = Field(default_factory=list)
    expected_abstention: bool | None = None
    answer_criteria: list[str] = Field(default_factory=list)


def load_dataset(path: str | Path) -> list[EvaluationCase]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    rows = data if isinstance(data, list) else data["cases"]
    return [EvaluationCase.model_validate(row) for row in rows]
