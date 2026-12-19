# HADE-QA Repository RAG

HADE-QA is the repository-comprehension RAG core for the **Intelligent Software
Repository Comprehension and Code Exploration** project. It scans and indexes
local source text, retrieves cited chunks, and exposes a Python service interface.

## Python 3.11 setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev,full]"
```

For a standard pip requirements workflow, use the root
[requirements.txt](requirements.txt):

```powershell
python -m pip install -r requirements.txt
```

`pyproject.toml` remains the source of truth for package metadata and dependency
groups.

ChromaDB is a required dependency and persists vectors under `.hade_qa/chroma`
by default. Override that location with `HADE_QA_CHROMA_DIR`. Each `project_id`
uses a separate persisted collection. `.hade_qa` is excluded from repository
scanning.

The default embedding backend is a deterministic local hashed fallback, so the
offline flow needs no model download or Gemini key. To use the pretrained Jina
code embedding model, set:

```powershell
$env:HADE_QA_USE_SENTENCE_TRANSFORMERS = "1"
$env:HADE_QA_EMBEDDING_MODEL = "jinaai/jina-embeddings-v2-base-code"
```

The optional model dependencies pin `transformers<5` for compatibility with the
Jina model's documented custom model code. If switching embedding backend or
model for an existing project, run `index_repository` again before querying;
stored metadata detects a mismatch and re-embeds the project.

## Gemini (opt-in)

The code reads `GEMINI_API_KEY` from the process environment. It does **not**
automatically load `.env.example`. Keep `.env.example` blank and never commit
real credentials. The default model is `gemini-3.5-flash-lite`; override it
with `GEMINI_MODEL` if needed. In PowerShell, set the key for the current terminal session
using a secure prompt:

```powershell
$secure = Read-Host "Gemini API key" -AsSecureString
$ptr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
try {
    $env:GEMINI_API_KEY = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($ptr)
} finally {
    [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($ptr)
}
```

Live generation is an explicit evaluation option and may incur API usage:

```powershell
python scripts/evaluate_hade_qa.py examples/evaluation_dataset.json --live
```

Without `--live`, the evaluator explicitly uses a mock generator and makes no
Gemini requests.

## Use the Python service

```python
from hade_qa.pipeline import HadeQA
from hade_qa.schemas import QuestionRequest

rag = HadeQA()
rag.index_repository(r"C:\path\to\repository", "project-123")
response = rag.ask(QuestionRequest(
    project_id="project-123",
    question="Where is authentication implemented?",
))
for citation in response.citations:
    print(citation.file_path, citation.start_line, citation.end_line)
```

`hade_qa.service.HadeQAService` wraps indexing, status, and ask operations for
backend callers. It is a Python integration contract, not an HTTP server or
FastAPI route implementation. See [backend integration](docs/BACKEND_INTEGRATION.md).

## Tests and offline workflow

```powershell
python -m pytest
python scripts/evaluate_hade_qa.py examples/evaluation_dataset.json
```

The example dataset uses a small checked-in repository fixture with annotated
files, line ranges, and import dependency chains. Its criteria are human-authored;
the evaluator reports retrieval/grounding-related metrics but does not judge
free-form answer criteria automatically.

## Evaluation and embedding comparison

Dataset entries provide `repository`, `project_id`, `question`,
`expected_evidence_files`, optional `expected_line_ranges`, and optional
`expected_dependency_chains`. Paths are relative to the dataset file's directory
unless absolute.

```powershell
python scripts/evaluate_hade_qa.py examples/evaluation_dataset.json
python scripts/benchmark_embeddings.py examples/evaluation_dataset.json
```

The evaluator reports precision/recall at K over unique file paths, file-level
recall, line-range overlap recall, citation precision/recall, heuristic claim
support and abstention accuracy when labeled, MRR, nDCG, and dependency-chain recall. A
dependency chain is recalled only when every expected import edge exists in the
indexed graph and all files in that chain are retrieved. Metrics are meaningful
only for the supplied annotations and corpus; they are not general accuracy
claims. Citation recall is measured against annotated relevant evidence, not all
retrieved chunks. Per-case output includes generated answers and validation
diagnostics for local inspection.

The answer pipeline checks that each factual sentence has a citation within the
retrieved evidence ranges. It requests one repair for unsupported claims or
missing/invalid citations; if the repaired answer still fails, it abstains.
Claim support remains a lexical heuristic rather than semantic proof.

The benchmark runs dense retrieval over the same parsed corpus and questions
using hashed and actual pretrained embeddings, and reports measured embedding
time/throughput and file-level retrieval metrics. It fails visibly if the model
cannot be downloaded or loaded; it does not substitute fallback results for the
pretrained run.

### Observed sample run

The checked-in 3-file/3-question fixture was run in a clean Python 3.11 CPU
environment (`k=5`). Results are shown for reproducibility, not as benchmark
claims:

| Backend | Load time | Document embedding | Throughput | Mean query encoding | File recall@5 | MRR |
|---|---:|---:|---:|---:|---:|---:|
| Hashed fallback | <0.001 s | 0.000176 s | 17,045 docs/s | 0.000046 s | 1.000 | 0.778 |
| Jina code embeddings | 19.248 s | 0.227 s | 13.24 docs/s | 0.0692 s | 1.000 | 1.000 |

This corpus is too small for general quality or performance conclusions. The
offline end-to-end evaluation on the same fixture measured Precision@5 0.333,
Recall@5 1.000, line-range recall 1.000, dependency-chain recall 1.000 for the
annotated chain case, citation precision/recall 1.000/1.000, and MRR/nDCG@5
1.000. Mean query time in the final run was 0.00982 s. The offline mock returns
the top retrieved code with its citation; this validates the RAG plumbing, not
natural-language answer quality. Free-form answer criteria are not automatically
evaluated.

### User-run live Gemini spot check

After adding citation validation and repair, a live run completed all three
fixture cases: all answers were supported, none abstained unexpectedly, and no
citation or unsupported-claim errors were reported. Observed citation
precision/recall, abstention accuracy, and heuristic claim support were all
1.000; mean query time was 3.51 s. This is a three-question smoke check, not a
general quality result. The SDK printed an AFC usage warning, but the requests
completed. Free-form answer criteria remain unevaluated automatically.

## Boundaries and limitations

- Repository code is read as text and is never executed. `.env` files, common
  private-key files, generated directories, and oversized files are skipped.
- Chroma persists vectors and chunk metadata; graph edges persist alongside it
  and load after application restart.
- The parser and dependency graph contain language-specific heuristics; import,
  HTTP-route, and database relationships may be unresolved.
- Claim support is an evidence-token-overlap heuristic, not a semantic proof.
- The service interface is not yet a deployed FastAPI endpoint.
