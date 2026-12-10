from collections import Counter
import math
import re
import numpy as np


class ScratchTFIDF:

    def __init__(self):
        self.vocab = []
        self.idf = {}

    def _tokenize(self, text: str) -> list[str]:
        return re.findall(r"\b[a-z0-9]+\b", text.lower())

    def fit_transform(self, documents: list[str]) -> list[list[float]]:
        tokenized_docs = [self._tokenize(doc) for doc in documents]
        num_docs = len(tokenized_docs)

        self.vocab = sorted({word for doc in tokenized_docs for word in doc})

        for word in self.vocab:
            df = sum(1 for doc in tokenized_docs if word in doc)
            self.idf[word] = math.log((num_docs + 1) / (df + 1)) + 1.0

        tfidf_matrix = []
        for doc in tokenized_docs:
            counts = Counter(doc)
            doc_len = len(doc)
            vector = [
                (
                    round((counts[word] / doc_len) * self.idf[word], 4)
                    if doc_len > 0
                    else 0.0
                )
                for word in self.vocab
            ]
            tfidf_matrix.append(vector)

        return tfidf_matrix


def tfidf_summarize(text: str, num_sentences: int = 2) -> str:
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", text.strip())
        if s.strip()
    ]
    if len(sentences) <= num_sentences:
        return text

    vectorizer = ScratchTFIDF()
    matrix = np.array(vectorizer.fit_transform(sentences))

    scored_sentences = []
    for idx, row in enumerate(matrix):
        active_weights = row[row > 0]
        score = float(np.mean(active_weights)) if len(active_weights) > 0 else 0.0
        scored_sentences.append((score, idx, sentences[idx]))

    top_k = sorted(scored_sentences, reverse=True)[:num_sentences]
    ordered = sorted(top_k, key=lambda x: x[1])
    return " ".join(item[2] for item in ordered)


if __name__ == "__main__":
    article = (
        "Edge AI executes machine learning models directly on local devices. "
        "Running inference locally protects user privacy and eliminates cloud"
        " latency. Post-training quantization shrinks model weights into"
        " ultra-low-bit formats. Consequently, compact hardware can run"
        " intelligent NLP pipelines offline."
    )
    print("Extractive Summary:\n", tfidf_summarize(article, num_sentences=2))