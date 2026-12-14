import hashlib
import json
import logging
import os
from pathlib import Path
from time import perf_counter

from hade_qa.config import HadeQAConfig
from hade_qa.models import Chunk, GraphEdge, ParsedFile, RetrievedChunk
from hade_qa.parsing.scanner import scan_repository
from hade_qa.parsing.parser import parse_file
from hade_qa.chunking.chunker import chunk_file
from hade_qa.embeddings.embedding import EmbeddingProvider
from hade_qa.retrieval.bm25 import BM25Index
from hade_qa.retrieval.hybrid import reciprocal_rank_fusion
from hade_qa.retrieval.vector_store import (
    ChromaVectorStore,
    chunk_from_record,
    chunk_metadata,
)
from hade_qa.query_analysis.analyzer import analyze_query
from hade_qa.dependency_graph.graph import build_dependency_graph
from hade_qa.reranking.reranker import cross_encoder_rerank
from hade_qa.generation.generator import AnswerGenerator, MockGenerator, GeminiGenerator
from hade_qa.validation.claim_validator import validate_claims
from hade_qa.validation.citations import citation_validation_errors
from hade_qa.schemas import (
    IndexStatus, QuestionRequest, AnswerResponse, Citation, Evidence,
)

logger = logging.getLogger(__name__)


class ProjectIndex:
    def __init__(self, project_id: str):
        self.project_id = project_id
        self.chunks: list[Chunk] = []
        self.parsed_files: list[ParsedFile] = []
        self.file_hashes: dict[str, str] = {}
        self.graph: list[GraphEdge] = []
        self.embedding_model: str | None = None
        self.embedding_backend: str | None = None


class HadeQA:
    def __init__(
        self,
        config: HadeQAConfig | None = None,
        generator: AnswerGenerator | None = None,
    ):
        self.config = config or HadeQAConfig.from_env()
        self.generator = generator
        self.embedding = EmbeddingProvider(
            self.config.embedding_model,
            use_pretrained=self.config.use_pretrained_embeddings,
        )
        self.vector_store = ChromaVectorStore(self.config.chroma_dir)
        self.graph_dir = self.config.chroma_dir / "graphs"
        self.projects: dict[str, ProjectIndex] = {}

    def index_repository(self, repository_path: str, project_id: str) -> IndexStatus:
        start = perf_counter()
        files, scan_stats = scan_repository(repository_path, self.config)
        root = Path(repository_path).resolve()
        index = self._load_project(project_id)
        old_chunks = list(index.chunks)
        old_hashes = {
            chunk.file_path: chunk.source_hash
            for chunk in old_chunks
        }
        parsed_files: list[ParsedFile] = []
        errors = list(scan_stats["errors"])
        failed_paths: set[str] = set()

        for path in files:
            relative_path = path.relative_to(root).as_posix()
            try:
                parsed = parse_file(path, root)
                parsed_files.append(parsed)
            except Exception as exc:
                failed_paths.add(relative_path)
                errors.append(f"{path}: {exc}")

        discovered_paths = {path.relative_to(root).as_posix() for path in files}
        removed_paths = set(old_hashes) - discovered_paths
        model_changed = bool(old_chunks) and (
            index.embedding_model != self.embedding.model_name
            or index.embedding_backend != self.embedding.backend
        )
        changed_parsed = [
            parsed for parsed in parsed_files
            if model_changed or old_hashes.get(parsed.file_path) != parsed.content_hash
        ]
        changed_paths = {parsed.file_path for parsed in changed_parsed}
        new_chunks = [
            chunk
            for parsed in changed_parsed
            for chunk in chunk_file(parsed, project_id)
        ]
        if new_chunks:
            texts = [
                f"{chunk.file_path}\n{chunk.symbol or ''}\n{chunk.content}"
                for chunk in new_chunks
            ]
            vectors = self.embedding.encode(texts)
            self.vector_store.upsert(
                ids=[chunk.chunk_id for chunk in new_chunks],
                embeddings=vectors,
                documents=[chunk.content for chunk in new_chunks],
                metadatas=[
                    chunk_metadata(
                        chunk,
                        self.embedding.model_name,
                        self.embedding.backend,
                    )
                    for chunk in new_chunks
                ],
                project_id=project_id,
            )

        preserved_chunks = [
            chunk for chunk in old_chunks
            if chunk.file_path not in changed_paths | removed_paths
        ]
        all_chunks = preserved_chunks + new_chunks
        self.vector_store.delete_missing(
            [chunk.chunk_id for chunk in all_chunks],
            project_id=project_id,
        )

        index.parsed_files = parsed_files
        index.chunks = all_chunks
        index.embedding_model = self.embedding.model_name
        index.embedding_backend = self.embedding.backend
        index.file_hashes = {
            parsed.file_path: parsed.content_hash for parsed in parsed_files
        }
        index.graph = build_dependency_graph(parsed_files)
        self._save_graph(project_id, index.graph)
        return IndexStatus(
            project_id=project_id,
            indexed_files=len(parsed_files),
            indexed_chunks=len(all_chunks),
            changed_files=len(changed_paths),
            removed_files=len(removed_paths),
            elapsed_seconds=perf_counter() - start,
            errors=errors,
        )

    def get_status(self, project_id: str) -> IndexStatus:
        index = self._load_project(project_id)
        if not index.chunks and not self._graph_path(project_id).is_file():
            raise KeyLookupError(project_id)
        return IndexStatus(
            project_id=project_id,
            indexed_files=len({chunk.file_path for chunk in index.chunks}),
            indexed_chunks=len(index.chunks),
            changed_files=0,
            removed_files=0,
            elapsed_seconds=0.0,
        )

    def ask(self, request: QuestionRequest) -> AnswerResponse:
        index = self._load_project(request.project_id)
        if not index.chunks:
            if not self._graph_path(request.project_id).is_file():
                raise KeyLookupError(request.project_id)
            return AnswerResponse(
                answer="I cannot answer this because the indexed repository contains no readable evidence.",
                citations=[],
                evidence=[],
                intent=analyze_query(request.question).intent,
                validation_status="insufficient",
                abstained=True,
            )
        if (
            index.embedding_model != self.embedding.model_name
            or index.embedding_backend != self.embedding.backend
        ):
            raise RuntimeError(
                "The configured embedding provider differs from the indexed vectors; "
                "reindex this project before querying."
            )

        analysis = analyze_query(request.question, request.conversation_history)
        bm25 = BM25Index([
            f"{chunk.file_path} {chunk.symbol or ''} {chunk.content}"
            for chunk in index.chunks
        ])
        history = " ".join(
            entry.get("content", "") for entry in request.conversation_history
        )
        retrieval_query = f"{history}\n{request.question}".strip()
        bm25_hits = bm25.search(retrieval_query, self.config.bm25_k)
        query_vector = self.embedding.encode([retrieval_query])[0]
        dense_records = self.vector_store.query(
            query_vector,
            self.config.dense_k,
            project_id=request.project_id,
        )
        index_by_id = {chunk.chunk_id: position for position, chunk in enumerate(index.chunks)}
        dense_hits = [
            (
                index_by_id[record["id"]],
                1.0 - float(record["distance"]),
            )
            for record in dense_records
            if record["id"] in index_by_id
        ]
        results = reciprocal_rank_fusion(
            bm25_hits, dense_hits, index.chunks, self.config.rrf_k
        )
        results = self._expand_graph(results, index, analysis.intent)
        results = cross_encoder_rerank(request.question, results, self.config.rerank_limit)

        evidence_text = "\n\n".join(
            f"[{item.chunk.file_path}:{item.chunk.start_line}-{item.chunk.end_line}] "
            f"{item.chunk.symbol or item.chunk.kind}\n{item.chunk.content}"
            for item in results
        )
        generator = self.generator or (GeminiGenerator(self.config.gemini_model)
                                       if os.getenv("GEMINI_API_KEY")
                                       else MockGenerator())
        answer = generator.generate(request.question, evidence_text, analysis.intent)
        validation = validate_claims(answer, results)
        citation_errors = citation_validation_errors(answer, results)

        repaired = False
        if validation.status in {"unsupported", "partial"} or citation_errors:
            issues = validation.unsupported_claims + citation_errors
            unsupported = "; ".join(issues)
            answer = generator.generate(
                request.question,
                evidence_text,
                analysis.intent,
                "Repair the answer using only the supplied evidence. Remove unsupported claims, "
                "cite every factual sentence inline with an exact supplied file and line range, "
                f"and do not invent citations. Issues to fix: {unsupported}",
            )
            repaired = True
            validation = validate_claims(answer, results)
            citation_errors = citation_validation_errors(answer, results)
            if validation.status in {"unsupported", "partial"} or citation_errors:
                answer = "I cannot verify these claims from the available repository evidence."
                validation.status = "insufficient"

        citations = [
            Citation(
                file_path=item.chunk.file_path,
                start_line=item.chunk.start_line,
                end_line=item.chunk.end_line,
                snippet=item.chunk.content[:500],
            )
            for item in results
        ]
        evidence = [
            Evidence(
                citation=citations[i],
                score=item.score,
                symbol=item.chunk.symbol,
            )
            for i, item in enumerate(results)
        ]
        abstained = validation.status == "insufficient"
        return AnswerResponse(
            answer=answer,
            citations=citations,
            evidence=evidence,
            intent=analysis.intent,
            validation_status=validation.status,
            abstained=abstained,
            unsupported_claims=validation.unsupported_claims,
            citation_errors=citation_errors,
            repaired=repaired,
        )

    def _load_project(self, project_id: str) -> ProjectIndex:
        if not project_id.strip():
            raise ValueError("project_id must not be empty")
        if project_id in self.projects:
            return self.projects[project_id]
        index = ProjectIndex(project_id)
        records = self.vector_store.get_all(project_id=project_id)
        index.chunks = [chunk_from_record(record) for record in records]
        if records:
            index.embedding_model = records[0]["metadata"].get("embedding_model")
            index.embedding_backend = records[0]["metadata"].get("embedding_backend")
        index.file_hashes = {
            chunk.file_path: chunk.source_hash
            for chunk in index.chunks
            if chunk.source_hash
        }
        index.graph = self._load_graph(project_id)
        self.projects[project_id] = index
        return index

    def _graph_path(self, project_id: str) -> Path:
        key = hashlib.sha256(project_id.encode("utf-8")).hexdigest()
        return self.graph_dir / f"{key}.json"

    def _save_graph(self, project_id: str, graph: list[GraphEdge]) -> None:
        self.graph_dir.mkdir(parents=True, exist_ok=True)
        target = self._graph_path(project_id)
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps([{
                "source": edge.source,
                "target": edge.target,
                "kind": edge.kind,
                "file_path": edge.file_path,
                "line": edge.line,
                "evidence": edge.evidence,
            } for edge in graph]),
            encoding="utf-8",
        )
        temporary.replace(target)

    def _load_graph(self, project_id: str) -> list[GraphEdge]:
        path = self._graph_path(project_id)
        if not path.is_file():
            return []
        try:
            values = json.loads(path.read_text(encoding="utf-8"))
            return [GraphEdge(**value) for value in values]
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            logger.warning("Could not restore project dependency graph for %s", project_id, exc_info=True)
            return []

    def _expand_graph(
        self,
        results: list[RetrievedChunk],
        index: ProjectIndex,
        intent: str,
    ) -> list[RetrievedChunk]:
        if not results:
            return results
        known_files = {chunk.file_path for chunk in index.chunks}
        visited = {item.chunk.file_path for item in results[:8]}
        frontier = set(visited)
        related_files: list[str] = []
        for _ in range(self.config.graph_depth):
            next_frontier: set[str] = set()
            for edge in index.graph:
                if edge.kind != "imports":
                    continue
                if intent in {"trace", "explain"} and edge.source in frontier:
                    candidate = edge.target
                elif intent == "modify" and edge.target in frontier:
                    candidate = edge.source
                else:
                    continue
                if candidate in known_files and candidate not in visited:
                    next_frontier.add(candidate)
            next_frontier -= visited
            related_files.extend(sorted(next_frontier))
            visited.update(next_frontier)
            frontier = next_frontier
            if not frontier:
                break

        existing = {item.chunk.chunk_id for item in results}
        for file_path in related_files:
            chunk = next(
                (item for item in index.chunks if item.file_path == file_path),
                None,
            )
            if chunk and chunk.chunk_id not in existing:
                results.append(RetrievedChunk(chunk, 0.15, {"graph": 0.15}))
            if len(results) >= self.config.rerank_limit + self.config.graph_limit:
                break
        return results[: self.config.rerank_limit + self.config.graph_limit]


class KeyLookupError(LookupError):
    pass
