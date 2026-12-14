import re
from hade_qa.models import RetrievedChunk
from hade_qa.path_utils import normalize_repository_path
from hade_qa.schemas import Evidence

_CITATION_PATTERN = re.compile(r"\[([^\]\r\n]+?):(\d+)(?:-(\d+))?\]")
_SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+|\r?\n+")
_ABSTENTION_PATTERN = re.compile(
    r"(?:"
    r"i (?:cannot|can't) (?:answer|verify)(?: this| these claims)?"
    r"(?: from| using)?(?: the)? available repository evidence"
    r"|insufficient evidence(?: to answer)?"
    r")[.!?]?",
    re.IGNORECASE,
)
EvidenceItem = RetrievedChunk | Evidence


def _cited_ranges(answer: str) -> list[tuple[str, int, int]]:
    return [
        (path, int(start), int(end or start))
        for path, start, end in _CITATION_PATTERN.findall(answer)
    ]


def citation_is_valid(
    file_path: str,
    start_line: int,
    end_line: int,
    evidence: list[EvidenceItem],
) -> bool:
    if start_line < 1 or end_line < start_line:
        return False
    expected_path = normalize_repository_path(file_path)
    for item in evidence:
        path, evidence_start, evidence_end = _evidence_range(item)
        if (
            normalize_repository_path(path) == expected_path
            and evidence_start <= start_line
            and end_line <= evidence_end
        ):
            return True
    return False


def citation_precision(answer: str, evidence: list[EvidenceItem]) -> float:
    citations = _cited_ranges(answer)
    if not citations:
        return 0.0
    valid = sum(
        citation_is_valid(path, start, end, evidence)
        for path, start, end in citations
    )
    return valid / len(citations)


def citation_recall(answer: str, evidence: list[EvidenceItem]) -> float:
    if not evidence:
        return 0.0
    citations = _cited_ranges(answer)
    recovered = 0
    for item in evidence:
        file_path, evidence_start, evidence_end = _evidence_range(item)
        if any(
            normalize_repository_path(path) == normalize_repository_path(file_path)
            and start <= evidence_end
            and end >= evidence_start
            and citation_is_valid(path, start, end, evidence)
            for path, start, end in citations
        ):
            recovered += 1
    return recovered / len(evidence)


def citation_validation_errors(
    answer: str,
    evidence: list[EvidenceItem],
) -> list[str]:
    errors: list[str] = []
    citations = _cited_ranges(answer)
    if not citations and not _ABSTENTION_PATTERN.fullmatch(answer.strip()):
        errors.append("Answer contains no source citations.")

    for path, start, end in citations:
        if not citation_is_valid(path, start, end, evidence):
            errors.append(f"Citation is outside retrieved evidence: [{path}:{start}-{end}].")

    for sentence in _SENTENCE_SPLIT_PATTERN.split(answer.strip()):
        claim = _CITATION_PATTERN.sub("", sentence).strip(" -*\t\r\n.!?`")
        if len(claim) <= 10 or _ABSTENTION_PATTERN.fullmatch(claim):
            continue
        if not _CITATION_PATTERN.search(sentence):
            errors.append(f"Factual sentence lacks a citation: {claim[:160]}")
    return errors


def build_citation(answer: str, evidence: list[RetrievedChunk]) -> str:
    if evidence:
        return answer
    return "I cannot answer this from the available repository evidence."


def _evidence_range(item: EvidenceItem) -> tuple[str, int, int]:
    if isinstance(item, RetrievedChunk):
        return (
            item.chunk.file_path,
            item.chunk.start_line,
            item.chunk.end_line,
        )
    return (
        item.citation.file_path,
        item.citation.start_line,
        item.citation.end_line,
    )
