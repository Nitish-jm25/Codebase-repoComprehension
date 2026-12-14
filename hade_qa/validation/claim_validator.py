import re
from dataclasses import dataclass

from hade_qa.models import RetrievedChunk
from hade_qa.validation.citations import _ABSTENTION_PATTERN


@dataclass(slots=True)
class ValidationResult:
    status: str
    unsupported_claims: list[str]
    repaired: bool = False


def split_claims(answer: str) -> list[str]:
    return [claim.strip() for claim in re.split(r"(?<=[.!])\s+", answer) if len(claim.strip()) > 10]


def validate_claims(answer: str, evidence: list[RetrievedChunk]) -> ValidationResult:
    if _ABSTENTION_PATTERN.fullmatch(answer.strip()):
        return ValidationResult("insufficient", [])

    evidence_text = "\n".join(
        f"{item.chunk.file_path} {item.chunk.symbol or ''} {item.chunk.content}"
        for item in evidence
    ).lower()
    claims = split_claims(answer)
    unsupported: list[str] = []
    evaluated_claims = 0
    for claim in claims:
        tokens = {
            token
            for token in re.findall(r"[A-Za-z_][A-Za-z0-9_]{3,}", claim.lower())
            if token not in {
                "based", "repository", "available", "evidence", "which", "that",
                "with", "function", "functions", "checks", "whether",
            }
        }
        if not tokens:
            continue
        evaluated_claims += 1
        supported_tokens = sum(1 for token in tokens if token in evidence_text)
        if supported_tokens / max(1, len(tokens)) < 0.35:
            unsupported.append(claim)
    if unsupported:
        status = (
            "partial"
            if len(unsupported) < evaluated_claims
            else "unsupported"
        )
    elif evidence:
        status = "supported"
    else:
        status = "insufficient"
    return ValidationResult(status, unsupported)
