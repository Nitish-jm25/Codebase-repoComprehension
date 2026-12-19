# HADE-QA Project Overview and Execution Plan

## 1. Project in one minute

**Project title:** Intelligent Software Repository Comprehension and Code
Exploration

**Core system name:** HADE-QA

**Simple idea:** A developer can ask a question about a software repository,
such as "Where is login handled?" The system searches the repository's code,
finds relevant files and lines, and returns an answer with citations so the
developer can check the original source.

**Why it is useful:** Understanding an unfamiliar or large codebase takes time.
Developers often have to search through many files and trace how they connect.
This project aims to make that exploration faster while showing the source
behind each answer.

**Current stage:** The Python question-answering and indexing core is
implemented and tested. A user-facing website, HTTP API server, and production
deployment have not yet been implemented.

## 2. Problem and proposed solution

### The problem

- New team members may not know where important features are implemented.
- A feature can span several files, so reading one file may not explain the
  whole flow.
- Basic text search can find words but may miss related code or dependencies.
- Answers from a language model should be checked against the actual source,
  rather than accepted without evidence.

### The proposed solution

HADE-QA indexes readable files in a local repository. When asked a question, it
combines text search and meaning-based search, considers relationships between
files, and returns an answer with file names and line ranges. The system checks
citations and support against the retrieved code; if it cannot verify an
answer, it can abstain instead of presenting it as certain.

### Who would use it and why

- **A student joining an existing project** can ask where a feature or class is
  implemented instead of opening files one by one.
- **A developer fixing a bug** can ask which files participate in a workflow
  and follow the returned citations.
- **A maintainer reviewing an unfamiliar repository** can use questions to
  navigate code and discover likely relationships between files.

The tool is intended to assist code exploration, not replace code review,
testing, documentation, or the developer's judgment.

### Example questions

- "Where is user authentication implemented?"
- "Which files are involved when a request connects to the database?"
- "What function parses this configuration file?"
- "How does this module depend on other modules?"
- "Can you find evidence for this behavior?"

The project answers questions about code that it can read and index. It does
not currently change, execute, build, or deploy the repository being examined.

## 3. How a question is answered

1. **Choose a repository.** The current Python interface accepts a local
   repository path and a project ID.
2. **Scan files safely.** The scanner skips common generated folders, binary
   files, environment files, private-key file types, and files over configured
   size limits. Repository source is read as text; it is not run.
3. **Understand and split files.** The parser extracts available code
   structure, then the chunker divides content into smaller pieces while
   retaining file and line information.
4. **Build the index.** Chunks are embedded and stored in ChromaDB. A
   dependency graph records detected relationships such as imports. File hashes
   help avoid reprocessing unchanged files.
5. **Search for evidence.** A question is analyzed and searched using BM25 text
   retrieval and dense vector retrieval. Results are combined, expanded with
   relevant dependency information, and reranked.
6. **Create and check an answer.** A generator uses the question and retrieved
   evidence. The system checks claims and citations against that evidence. It
   attempts one repair when needed and abstains if the answer still cannot be
   supported.
7. **Return results.** The response includes the answer, citations, snippets,
   evidence scores, detected intent, and validation status.

The current offline evaluation uses a mock answer generator. An optional
Gemini-backed generator can produce natural-language responses when configured.
The project uses existing embedding/model components; it does not train a new
large language model.

### What the full user experience is intended to be

The planned application would let a user:

1. Open the application and choose a repository folder they are allowed to
   inspect.
2. Start indexing and see whether it is queued, running, complete, or failed.
3. Ask a question in a chat-like screen.
4. Read the answer and open the cited file and line range in the interface.
5. See a clear "not enough evidence" response when the repository does not
   support an answer.

This is the target experience, not a feature set that is already available in
the current repository.

### Planned end-to-end architecture

```text
User
  |
  v
Web interface (planned)
  |  repository choice, indexing status, question, cited answer
  v
HTTP API and access checks (planned)
  |
  v
HadeQA Python service (implemented core)
  |-- scanner -> parser -> chunks -> embeddings
  |                                  |
  |                                  v
  |                         ChromaDB vector index
  |-- dependency graph ----------------|
  |-- question -> text + vector search -> rerank -> evidence
  |-- answer generation -> citation/support checks -> response
  |
  v
Answer plus source file and line citations
```

In an initial college demonstration, the interface and API can run locally and
read a repository folder selected on that computer. Running indexing in a
separate background worker is an optional later improvement if indexing takes
too long for a normal API request; a job queue should not be added unless the
chosen scope needs it.

### Key ideas in plain language

- **RAG (retrieval-augmented generation):** First find relevant source code,
  then ask a language model to answer using that evidence. The model is not
  expected to answer from general knowledge alone.
- **Chunk:** A manageable piece of a source file. Each chunk keeps its file
  name and line numbers so it can be cited.
- **Embedding / vector search:** A numerical representation of text used to
  find code with a similar meaning, even when it does not use exactly the same
  words as the question.
- **BM25 text search:** A conventional search method that finds matching words
  and terms.
- **Hybrid retrieval:** Combining BM25 results with vector-search results to
  use both exact terms and similarity of meaning.
- **Dependency graph:** A map of detected relationships between source files,
  such as one file importing another.
- **Reranking:** Reordering candidate code chunks so the most useful evidence
  appears near the top.
- **Citation validation:** Checking whether the answer's cited file and line
  range exist in the evidence supplied to the answer generator.

## 4. What is implemented now

The current repository contains the Python core under `hade_qa/`:

- Repository scanning with file exclusions and size limits.
- Parsing, chunking, and source line tracking.
- Configurable embeddings, including an offline deterministic fallback and an
  optional pretrained embedding model.
- Persistent ChromaDB storage, per-project indexing, and incremental handling
  of changed and removed files.
- BM25 plus vector retrieval, reciprocal-rank fusion, reranking, and
  dependency-graph expansion.
- Optional Gemini answer generation. Live model use requires a configured key,
  may require network access, and can incur usage charges. The evaluation
  script exposes it through its explicit `--live` option.
- Citation and claim-support checks, one repair attempt, and abstention when
  evidence is insufficient.
- A Python service adapter and Pydantic request/response models for a future
  backend to call.
- An evaluation script, an embedding benchmark script, a small annotated sample
  repository, and automated tests.

### What a user can do today

The core can be installed and called from Python, or exercised using the
included evaluation scripts. It is not currently a standalone application with
login, repository upload, a chat screen, or a REST API.

## 5. Technology used

### Already present in the repository

- **Language:** Python 3.11 or newer.
- **Package and project configuration:** `pyproject.toml`; `requirements.txt`
  provides a pip installation entry point.
- **Validation and data models:** Pydantic.
- **Persistent vector index:** ChromaDB.
- **Text search and retrieval:** BM25, dense vectors, reciprocal-rank fusion,
  dependency graph expansion, and reranking.
- **Optional AI components:** sentence-transformers / Jina embeddings and
  Google Gemini.
- **Tests:** pytest.

The exact dependencies and optional groups are defined in `pyproject.toml`.
The default embedding fallback supports an offline flow. Pretrained models and
Gemini are optional and have additional environment and network requirements.

### Suggested tools for the not-yet-built application

These are implementation recommendations, not existing project dependencies
or mentor-approved decisions:

| Part | Suggested tool | Purpose |
|---|---|---|
| Web/API backend | FastAPI with the existing Python service | Expose endpoints for indexing, status, and questions without rewriting the RAG core. |
| Input and response validation | Existing Pydantic models | Keep API data consistent with the Python service contracts. |
| Web interface | A small React + TypeScript application, if a browser interface is required | Let the user select a repository, ask questions, and inspect citations. |
| Vector index | Existing ChromaDB | Persist searchable code chunks and their metadata. |
| Relational database | Start without one for a single-user local demo; consider PostgreSQL if multi-user accounts and shared project metadata are approved | Store accounts, repository records, and task status if the product needs them. |
| Background jobs | Add a worker and queue only if indexing must run asynchronously | Keep long indexing jobs from blocking the web request. The queue technology remains undecided. |
| Packaging and deployment | Docker is a possible later option | Make the API and interface easier to run consistently after local validation. |
| Version control and collaboration | Git and GitHub | Track source changes, review code, and share the project. |

For a simple first complete demo, prefer a local FastAPI service and a minimal
interface. Do not add a database, task queue, hosted AI service, or cloud
deployment unless the agreed requirements justify it.

### Repository map

| Location | Role |
|---|---|
| `hade_qa/` | Implemented Python indexing, retrieval, generation, validation, and service code. |
| `hade_qa/parsing/`, `chunking/`, `embeddings/` | Prepare repository files and searchable chunks. |
| `hade_qa/retrieval/`, `dependency_graph/`, `reranking/` | Find and rank evidence. |
| `hade_qa/generation/`, `validation/` | Form answers and check evidence/citations. |
| `hade_qa/evaluation/` | Load evaluation cases, calculate metrics, and benchmark embeddings. |
| `scripts/` | Command-line evaluation and embedding benchmark scripts. |
| `tests/` | Automated tests and the small evaluation-repository fixture. |
| `examples/` | The annotated example evaluation dataset. |
| `docs/` | Setup, integration, status, project explanation, and execution planning. |
| `backend/` and `frontend/` | Application code is not implemented yet; these parts remain planned work. |

## 6. Current setup and demonstration

From the repository root on Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest
python scripts/evaluate_hade_qa.py examples/evaluation_dataset.json
```

The Python API can also be used directly:

```python
from hade_qa.pipeline import HadeQA
from hade_qa.schemas import QuestionRequest

rag = HadeQA()
rag.index_repository(r"C:\path\to\repository", "my-project")
result = rag.ask(QuestionRequest(
    project_id="my-project",
    question="Where is authentication implemented?",
))

print(result.answer)
for citation in result.citations:
    print(citation.file_path, citation.start_line, citation.end_line)
```

The sample evaluation dataset is intentionally small. It is useful for a
repeatable demonstration and regression tests, not for proving broad accuracy
or production performance.

## 7. Current validation and limitations

### Existing validation

- The latest recorded full test run completed with **27 tests passing**.
- The sample evaluation checks retrieval, line ranges, dependency-chain
  retrieval, citation behavior, and related metrics on a three-file,
  three-question fixture.
- A small live Gemini check has previously completed, but it is not a
  comprehensive evaluation.

### Limitations to explain honestly

- **Small evaluation set:** Three sample questions cannot establish quality on
  real projects. Larger, varied repositories and independently checked expected
  answers are needed.
- **Heuristic analysis:** Parsing and dependency detection can miss language
  constructs and relationships. Claim support uses lexical overlap; it is not
  proof that an answer is semantically correct.
- **No full application yet:** There is no implemented frontend or deployed
  FastAPI service. Existing backend integration is a Python adapter and
  interface contract only.
- **Access control is a future backend responsibility:** A real service must
  authenticate users and ensure each user can only index authorized repository
  paths. The current core expects a caller to provide a local path.
- **Optional model requirements:** Pretrained embeddings and live generation
  need extra packages and may need internet access. Gemini use can incur
  charges.
- **Scale and operations are not yet established:** Indexing large real-world
  repositories, concurrent users, backups, deployment, and monitoring need
  further design and testing.

## 8. Work still pending

The following items are proposed next steps, not features already delivered:

1. **Finalize requirements with the mentor.** Decide whether the target is a
   local desktop-style demo or a deployed multi-user website; confirm supported
   languages, user stories, privacy rules, and success measures.
2. **Improve evaluation before claiming quality.** Add varied repositories,
   manually check question-to-file and question-to-line labels, add questions
   that should not be answerable, and document the metrics.
3. **Improve core behavior from evidence.** Review real evaluation failures;
   decide which parser, dependency extraction, ranking, or citation issues
   matter most and address them with focused tests.
4. **Implement and test the API.** Expose index, index-status, and ask
   operations around `HadeQAService`. Validate repository paths, return clear
   errors, and add authentication/authorization if the service is shared or
   deployed.
5. **Implement the interface.** Build repository selection, indexing progress,
   question input, answer display, and navigable citations. Display
   insufficient-evidence results clearly.
6. **Integrate and test the whole application.** Exercise the browser-to-API-to-
   index flow, restart persistence, unavailable repositories, empty indexes,
   model failures, and unauthorized access.
7. **Prepare the demo and final review.** Re-run tests and evaluations,
   document setup and costs, review privacy/security, and make conclusions that
   match the evaluation evidence.

## 9. Suggested plan of execution

This is a practical sequence; durations are initial estimates and should be
revised with the mentor based on team size and course deadlines.

| Phase | Main work | Deliverable / completion check |
|---|---|---|
| 1. Scope and baseline | Confirm user scenarios, target languages, privacy constraints, and evaluation measures. Run the existing tests and sample evaluation. | Approved scope, recorded baseline, and clear success criteria. |
| 2. Evaluation and core improvements | Create a larger manually checked dataset; analyze retrieval, citation, and abstention failures; improve the core where evidence supports changes. | Repeatable evaluation report with results and known limitations. |
| 3. Backend service | Implement index, status, and question API endpoints around `HadeQAService`; validate repository paths and add access control appropriate to the deployment. | API tests show valid use works and invalid or unauthorized paths are rejected. |
| 4. User interface | Build repository selection, indexing status, question input, answers, and source citations. | A user can complete the main flow without calling Python directly. |
| 5. Integration and reliability | Test the UI-to-API-to-RAG flow, restarts, errors, persistence, and privacy boundaries. | Automated integration tests and a reproducible end-to-end demo. |
| 6. Deployment and final review | Deploy only if required; document setup, evaluation, security decisions, costs, and limitations. | Mentor-reviewable demo, final report, and evidence-based conclusions. |

### Suggested definition of done

- A user can index an authorized repository and ask a code question through the
  application.
- Answers show source citations that point to the indexed repository.
- Unanswerable questions are handled clearly rather than answered with
  unsupported certainty.
- Core behavior is tested on a representative, manually verified evaluation
  set, not just the included toy fixture.
- Repository access, secrets, errors, setup, and system limitations are
  documented and reviewed.

## 10. Simple explanation for a mentor

> I am developing a repository-comprehension assistant for software projects.
> It indexes code and relationships between files so a developer can ask
> questions in plain language and receive answers linked to the source files
> and line numbers. The goal is to reduce the time needed to understand an
> unfamiliar codebase while making answers easier to verify. The current
> milestone is the tested Python search-and-answer core. The proposed next
> milestones are to validate it on larger real examples, add a secure API and
> simple interface, and then test the complete workflow. I will report quality
> using a manually checked evaluation set and clearly state where the system
> remains uncertain.

## 11. Approval discussion points

Ask the mentor to confirm:

- Is the problem statement and intended student/developer audience appropriate?
- Which programming languages should the first usable version support?
- Is a local-only demo acceptable, or is a deployed web application required?
- What data/privacy rules should apply to source repositories and external AI
  services?
- What minimum evaluation size and success criteria should be used for the
  final review?
- Which deliverables and deadlines should be treated as mandatory?

## 12. Useful project references

- [Project README](../README.md) — setup, usage, evaluation, and current
  limitations.
- [Project status](./PROJECT_STATUS.md) — previously completed work and
  recorded validation results.
- [Backend integration contract](./BACKEND_INTEGRATION.md) — how a future
  backend can call the Python service.
