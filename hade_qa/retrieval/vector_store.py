import hashlib
import json
from pathlib import Path
from typing import Any


class ChromaVectorStore:
    """Persistent vector storage with one isolated Chroma collection per project."""

    def __init__(self, persist_directory: str | Path, collection_name: str = "hade_qa"):
        try:
            import chromadb
        except ImportError as exc:
            raise RuntimeError("Install the required 'chromadb' dependency") from exc

        self.persist_directory = Path(persist_directory).resolve()
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(self.persist_directory))
        self._collection_prefix = collection_name

    def _collection(self, project_id: str) -> Any:
        if not project_id.strip():
            raise ValueError("project_id must not be empty")
        suffix = hashlib.sha256(project_id.encode("utf-8")).hexdigest()[:32]
        return self._client.get_or_create_collection(
            name=f"{self._collection_prefix}_{suffix}",
            metadata={"hnsw:space": "cosine", "project_id": project_id},
        )

    def upsert(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, str | int | float | bool]],
        *,
        project_id: str = "default",
    ) -> None:
        if not (len(ids) == len(embeddings) == len(documents) == len(metadatas)):
            raise ValueError("ids, embeddings, documents, and metadatas must have equal lengths")
        if not ids:
            return
        if any(metadata.get("project_id") != project_id for metadata in metadatas):
            raise ValueError("all metadata project_ids must match the target project")
        self._collection(project_id).upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

    def get_all(self, *, project_id: str = "default") -> list[dict[str, Any]]:
        collection = self._collection(project_id)
        records = collection.get(
            where={"project_id": project_id},
            include=["documents", "metadatas"],
        )
        return [
            {
                "id": records["ids"][index],
                "document": records["documents"][index],
                "metadata": records["metadatas"][index],
            }
            for index in range(len(records["ids"]))
        ]

    def delete_missing(self, ids: list[str], *, project_id: str = "default") -> None:
        collection = self._collection(project_id)
        records = collection.get(
            where={"project_id": project_id},
            include=[],
        )
        stale = set(records["ids"]) - set(ids)
        if stale:
            collection.delete(ids=sorted(stale), where={"project_id": project_id})

    def delete_files(self, file_paths: list[str], *, project_id: str) -> None:
        if not file_paths:
            return
        self._collection(project_id).delete(
            where={
                "$and": [
                    {"project_id": project_id},
                    {"file_path": {"$in": file_paths}},
                ]
            }
        )

    def query(
        self,
        vector: list[float],
        limit: int = 30,
        *,
        project_id: str = "default",
    ) -> list[dict[str, Any]]:
        collection = self._collection(project_id)
        count = collection.count()
        if count == 0:
            return []
        result = collection.query(
            query_embeddings=[vector],
            n_results=min(limit, count),
            where={"project_id": project_id},
            include=["documents", "metadatas", "distances"],
        )
        return [
            {
                "id": result["ids"][0][index],
                "distance": result["distances"][0][index],
                "document": result["documents"][0][index],
                "metadata": result["metadatas"][0][index],
            }
            for index in range(len(result["ids"][0]))
        ]


def chunk_metadata(
    chunk: Any,
    embedding_model: str,
    embedding_backend: str,
) -> dict[str, str | int]:
    return {
        "project_id": chunk.project_id,
        "embedding_model": embedding_model,
        "embedding_backend": embedding_backend,
        "file_path": chunk.file_path,
        "language": chunk.language,
        "content_hash": chunk.content_hash,
        "source_hash": chunk.source_hash,
        "start_line": chunk.start_line,
        "end_line": chunk.end_line,
        "symbol": chunk.symbol or "",
        "kind": chunk.kind,
        "imports_json": json.dumps(chunk.imports),
    }


def chunk_from_record(record: dict[str, Any]) -> Any:
    from hade_qa.models import Chunk

    metadata = record["metadata"]
    return Chunk(
        chunk_id=record["id"],
        project_id=metadata["project_id"],
        file_path=metadata["file_path"],
        language=metadata["language"],
        content=record["document"],
        content_hash=metadata["content_hash"],
        start_line=int(metadata["start_line"]),
        end_line=int(metadata["end_line"]),
        symbol=metadata.get("symbol") or None,
        kind=metadata.get("kind", "text"),
        imports=tuple(json.loads(metadata.get("imports_json", "[]"))),
        source_hash=metadata.get("source_hash", ""),
    )
