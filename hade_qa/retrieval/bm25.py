import math
import re


def tokenize(text: str) -> list[str]:
    return [term for term in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text.lower()) if len(term) > 1]


class BM25Index:
    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75):
        self.documents = [tokenize(document) for document in documents]
        self.k1 = k1
        self.b = b
        self.avgdl = sum(map(len, self.documents)) / max(1, len(self.documents))
        self.df: dict[str, int] = {}
        for document in self.documents:
            for term in set(document):
                self.df[term] = self.df.get(term, 0) + 1

    def search(self, query: str, limit: int = 30) -> list[tuple[int, float]]:
        terms = tokenize(query)
        scores: list[tuple[int, float]] = []
        for index, document in enumerate(self.documents):
            frequencies: dict[str, int] = {}
            for term in document:
                frequencies[term] = frequencies.get(term, 0) + 1
            score = 0.0
            for term in terms:
                frequency = frequencies.get(term, 0)
                if not frequency:
                    continue
                df = self.df.get(term, 0)
                idf = math.log(1 + (len(self.documents) - df + 0.5) / (df + 0.5))
                denominator = frequency + self.k1 * (1 - self.b + self.b * len(document) / max(1, self.avgdl))
                score += idf * frequency * (self.k1 + 1) / denominator
            if score:
                scores.append((index, score))
        return sorted(scores, key=lambda item: item[1], reverse=True)[:limit]
