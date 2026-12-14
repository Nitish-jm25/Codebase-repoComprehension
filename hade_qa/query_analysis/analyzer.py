import re
from dataclasses import dataclass


@dataclass(slots=True)
class QueryAnalysis:
    intent: str
    terms: list[str]
    identifiers: list[str]
    expanded_terms: list[str]


def analyze_query(question: str, history: list[dict] | None = None) -> QueryAnalysis:
    text = " ".join([*(h.get("content", "") for h in (history or [])), question])
    lower = text.lower()
    if any(word in lower for word in ("change", "modify", "add", "implement", "feature", "which files")):
        intent = "modify"
    elif any(word in lower for word in ("trace", "happen", "when", "flow", "process", "login")):
        intent = "trace"
    elif any(word in lower for word in ("where", "which file", "find", "located", "handle")):
        intent = "locate"
    else:
        intent = "explain"

    identifiers = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*(?:/[A-Za-z0-9_.-]+)?\b", question)
    common = {"the", "a", "an", "is", "are", "does", "do", "what", "which", "where", "how", "file", "files"}
    terms = [term.lower() for term in identifiers if term.lower() not in common]
    return QueryAnalysis(intent, list(dict.fromkeys(terms)), identifiers, terms)
