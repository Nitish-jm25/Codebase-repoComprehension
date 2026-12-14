# HADE-QA Status

## Completed and verified

- Persistent ChromaDB indexing and dense retrieval; each project ID maps to an
  isolated collection.
- Chunk metadata stores source hashes and embedding backend/model. Unchanged
  files are not re-embedded; changed models force reindexing.
- Dependency graph metadata persists beside Chroma and reloads in a separate
  Python process.
- Evaluation reports file-level, line-range, dependency-chain, citation,
  claim-overlap, abstention, MRR, nDCG, query-time, and indexing metrics.
- The previous zero-score example was investigated: the broad question
  "Explain the project architecture" was labeled against `hade_qa/pipeline.py`
  even though retrieval returned other files. The expected evidence did exist
  in the index; the question/label pair was not a useful retrieval test. The
  seed now uses a small fixture repository with answerable questions and
  annotated file paths, line ranges, and import chains.
- `.env` and common private-key files are excluded from repository scanning.
- Backend-facing Pydantic service methods and response contracts have tests.
- Gemini prompts now require citations on every factual sentence and prohibit
  invented paths/line numbers. The pipeline validates citations against retrieved
  ranges, attempts one repair for unsupported claims or citation errors, and
  abstains if the repair remains invalid. Evaluation output now includes the
  generated answer and validation diagnostics; citation recall uses annotated
  relevant evidence instead of every retrieved chunk.
- The offline mock returns the top retrieved source code with its citation so
  offline evaluation validates retrieval and citation plumbing without
  pretending to test natural-language answer quality.

## Final validation

Clean Python 3.11 environment:

- Installed with `python -m pip install -e ".[dev,full]"`.
- `python -m pytest`: **27 passed**.
- Offline evaluation completed on the 3-case fixture:
  - Precision@5: **0.333**
  - Recall@5 / file-level recall: **1.000**
  - Line-range recall: **1.000**
  - Dependency-chain recall: **1.000** (one case includes annotated chains)
  - MRR / nDCG@5: **1.000**
  - Citation precision / recall: **1.000 / 1.000**
  - Abstention accuracy: **1.000** (three labeled answerable cases)
  - Mean query time: **0.00982 s** (observed final run after grounding changes)
- A fresh Chroma directory indexed 3 files/3 chunks, and reindexing recognized
  all files as unchanged.

## Measured embedding comparison

Executed on CPU in the clean Python 3.11 environment over the same 3 chunks and
3 questions, `k=5`:

- Hashed fallback: document embedding **0.000176 s**, **17,045 docs/s**,
  mean query embedding **0.000046 s**, file recall@5 **1.000**, MRR **0.778**.
- Jina `jinaai/jina-embeddings-v2-base-code`: model load **19.248 s**,
  document embedding **0.227 s**, **13.24 docs/s**, mean query embedding
  **0.0692 s**, file recall@5 **1.000**, MRR **1.000**.

These are observed timings on a tiny synthetic fixture, not a statistically
meaningful performance or quality claim. The actual pretrained model loaded and
ran after pinning `transformers<5`.

## Live Gemini status and remaining limitations

- The user reran `--live` after citation hardening. All three Gemini calls
  completed; all answers were supported, non-abstained, and had no citation
  errors or unsupported claims. Citation precision/recall, abstention accuracy,
  and heuristic claim support were **1.000**; mean query time was **3.51 s**.
  The SDK printed an AFC usage warning, but requests succeeded. This is a
  three-question smoke check, not a general quality result.
- The fixture is small and synthetic; performance must be remeasured on a
  representative annotated repository corpus.
- `answer_criteria` are displayed but not automatically judged. The claim
  support rate uses lexical overlap, not semantic proof.
- Parsing and dependency extraction remain partly heuristic; route and database
  relationships may be unresolved.
- Backend integration is a Python service adapter, not deployed FastAPI routes,
  Celery tasks, PostgreSQL metadata, or Redis integration.
- Precision@5 is low for this small corpus because only three files exist and
  one file is relevant; it is not an accuracy estimate.
