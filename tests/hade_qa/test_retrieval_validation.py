from hade_qa.retrieval.bm25 import BM25Index
from hade_qa.models import Chunk, RetrievedChunk
from hade_qa.validation.claim_validator import validate_claims


def test_bm25_and_claim_validation():
    index = BM25Index(["authentication login", "database postgres"])
    hits = index.search("login", 5)
    assert hits and hits[0][0] == 0

    chunk = Chunk(
        chunk_id="1", project_id="p", file_path="src/auth.py",
        language="python", content="def login(user): return authenticate(user)",
        content_hash="hash", start_line=1, end_line=1, symbol="login",
    )
    evidence = [RetrievedChunk(chunk, 1.0)]
    assert validate_claims("The login function authenticates the user.", evidence).status != "insufficient"
    assert validate_claims("The moon controls every database.", evidence).status in {"partial", "unsupported"}
