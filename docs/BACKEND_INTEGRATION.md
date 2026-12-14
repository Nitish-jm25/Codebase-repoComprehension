# Backend Integration

The RAG core is independent of FastAPI and frontend code.

## Python interface

```python
from hade_qa.pipeline import HadeQA
from hade_qa.service import HadeQAService
from hade_qa.schemas import IndexRequest, QuestionRequest

service = HadeQAService(HadeQA())
index_status = service.index_repository(IndexRequest(
    repository_path="/validated/local/repository",
    project_id="project-id",
))
status = service.indexing_status("project-id")
answer = service.ask(QuestionRequest(
    project_id="project-id",
    question="How does registration work?",
    conversation_history=[],
))
```

The service methods return Pydantic models defined in `hade_qa/schemas.py`.
Indexing stores embeddings and chunk metadata in persistent Chroma collections;
graph metadata is stored beside Chroma. The collection name is derived from the
project ID and each query is filtered to that project. Reusing the same storage
directory and project ID restores the index after process restart. A changed
embedding backend/model requires reindexing before querying.

This package does not create FastAPI routes or Celery tasks. The backend owns
HTTP authentication, path authorization, task scheduling, and conversion of
these Python calls into its API contract.

## Response contract

`AnswerResponse` contains:

- `answer`: grounded answer or abstention text
- `citations`: file path, line range, and snippet
- `evidence`: score and optional symbol
- `intent`: locate, explain, trace, or modify
- `validation_status`: supported, unsupported, partial, or insufficient based
  on the current heuristic claim/evidence overlap check
- `abstained`: whether the system withheld an answer
- `unsupported_claims`: claims with insufficient lexical overlap with evidence
- `repaired`: whether one repair generation was attempted

## Security boundary

The backend must validate and resolve repository paths before passing them to
the service. The RAG core only reads text files and never imports or executes
repository code. Source comments and documentation are evidence, not instructions.
Environment files and common private-key files are excluded from indexing.
