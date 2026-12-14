import hashlib
import math
import os


class EmbeddingProvider:
    def __init__(
        self,
        model_name: str = "jinaai/jina-embeddings-v2-base-code",
        use_pretrained: bool | None = None,
    ):
        self.model_name = model_name
        self._model = None
        self.backend = "hashed"
        should_load_model = (
            os.getenv("HADE_QA_USE_SENTENCE_TRANSFORMERS", "0") == "1"
            if use_pretrained is None
            else use_pretrained
        )
        if should_load_model:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(model_name, trust_remote_code=True)
            except Exception as exc:
                raise RuntimeError(
                    f"Could not load pretrained embedding model {model_name!r}: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
            self.backend = "sentence-transformers"

    def encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if self._model is not None:
            vectors = self._model.encode(texts, normalize_embeddings=True)
            return [vector.tolist() for vector in vectors]
        return [hashed_embedding(text) for text in texts]


def hashed_embedding(text: str, dimensions: int = 256) -> list[float]:
    vector = [0.0] * dimensions
    for token in text.lower().split():
        digest = hashlib.sha1(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "little") % dimensions
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[index] += sign
    norm = math.sqrt(sum(value * value for value in vector))
    return [value / norm for value in vector] if norm else vector


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))
