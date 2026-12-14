from dataclasses import dataclass, field
@dataclass(slots=True)
class Symbol:
    name: str
    kind: str
    start_line: int
    end_line: int
    qualified_name: str


@dataclass(slots=True)
class Chunk:
    chunk_id: str
    project_id: str
    file_path: str
    language: str
    content: str
    content_hash: str
    start_line: int
    end_line: int
    symbol: str | None = None
    kind: str = "text"
    imports: tuple[str, ...] = ()
    source_hash: str = ""


@dataclass(slots=True)
class GraphEdge:
    source: str
    target: str
    kind: str
    file_path: str
    line: int
    evidence: str


@dataclass(slots=True)
class RetrievedChunk:
    chunk: Chunk
    score: float
    sources: dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class ParsedFile:
    file_path: str
    language: str
    content: str
    content_hash: str
    symbols: list[Symbol] = field(default_factory=list)
    imports: tuple[str, ...] = ()
