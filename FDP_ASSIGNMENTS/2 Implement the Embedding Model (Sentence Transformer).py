import numpy as np
from sentence_transformers import SentenceTransformer


class SentenceVectorDatabase:

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.embeddings = None
        self.sentences = []

    def insert_sentences(self, sentences: list[str]):
        self.sentences = sentences
        self.embeddings = self.model.encode(
            sentences, normalize_embeddings=True
        )

    def query(self, text: str, top_k: int = 2):
        q_emb = self.model.encode([text], normalize_embeddings=True)[0]
        scores = self.embeddings @ q_emb
        top_idx = np.argsort(scores)[::-1][:top_k]
        return [(self.sentences[i], float(scores[i])) for i in top_idx]


if __name__ == "__main__":
    sentences = [
        "Generative AI creates text, images, and source code.",
        "Retrieval-Augmented Generation grounds LLMs with external facts.",
        "N-grams model contiguous word sequences in NLP.",
        "Low-bit quantization compresses neural networks for edge hardware.",
    ]

    vdb = SentenceVectorDatabase()
    vdb.insert_sentences(sentences)

    print("Stored Vector Database Shape:", vdb.embeddings.shape)
    for idx, (sent, vec) in enumerate(zip(vdb.sentences, vdb.embeddings)):
        print(f"Sentence {idx + 1}: {sent}")
        print(f"  Embedding (first 5 dims): {np.round(vec[:5], 4)}")

    print("\nQuery Results:")
    for sent, score in vdb.query(
        "How to compress AI models for edge devices?", top_k=2
    ):
        print(f"  [{score:.4f}] {sent}")