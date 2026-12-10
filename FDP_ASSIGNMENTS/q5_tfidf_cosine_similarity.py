from collections import Counter
import math
import re
import numpy as np


class ScratchTFIDFCosine:

    def __init__(self):
        self.vocab = []
        self.idf = {}

    def _tokenize(self, text: str) -> list[str]:
        return re.findall(r"\b[a-z0-9]+\b", text.lower())

    def fit_transform(self, documents: list[str]) -> np.ndarray:
        tokenized = [self._tokenize(d) for d in documents]
        n_docs = len(tokenized)
        self.vocab = sorted({w for doc in tokenized for w in doc})

        for word in self.vocab:
            df = sum(1 for doc in tokenized if word in doc)
            self.idf[word] = math.log((n_docs + 1) / (df + 1)) + 1.0

        matrix = []
        for doc in tokenized:
            counts = Counter(doc)
            length = len(doc)
            matrix.append(
                [
                    (counts[w] / length) * self.idf[w] if length > 0 else 0.0
                    for w in self.vocab
                ]
            )
        return np.array(matrix, dtype=np.float32)

    def transform_query(self, query: str) -> np.ndarray:
        tokens = self._tokenize(query)
        counts = Counter(tokens)
        length = len(tokens)
        return np.array(
            [
                (counts[w] / length) * self.idf.get(w, 0.0) if length > 0 else 0.0
                for w in self.vocab
            ],
            dtype=np.float32,
        )

    @staticmethod
    def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        denom = np.linalg.norm(vec_a) * np.linalg.norm(vec_b)
        return float(np.dot(vec_a, vec_b) / denom) if denom > 0 else 0.0


if __name__ == "__main__":
    docs = [
        "Deep learning models run efficiently with quantization.",
        "TF-IDF and cosine similarity measure document relevance.",
        "Autonomous agents use memory, tools, and planning.",
    ]
    model = ScratchTFIDFCosine()
    doc_vectors = model.fit_transform(docs)

    query = "How do agents use planning and memory?"
    q_vec = model.transform_query(query)

    for idx, d_vec in enumerate(doc_vectors):
        sim = model.cosine_similarity(q_vec, d_vec)
        print(f"Cosine Similarity with Doc {idx + 1}: {sim:.4f} -> {docs[idx]}")