import numpy as np


class CustomVectorDB:

    def __init__(self, dimension: int):
        self.dimension = dimension
        self.vectors = []
        self.documents = []

    def add(self, vector, document: str):
        vec = np.asarray(vector, dtype=np.float32)
        if vec.shape[0] != self.dimension:
            raise ValueError(
                f"Expected dimension {self.dimension}, got {vec.shape[0]}"
            )
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        self.vectors.append(vec)
        self.documents.append(document)

    def search(self, query_vector, top_k: int = 2):
        if not self.vectors:
            return []
        q = np.asarray(query_vector, dtype=np.float32)
        norm = np.linalg.norm(q)
        if norm > 0:
            q = q / norm

        index_matrix = np.vstack(self.vectors)
        scores = index_matrix @ q
        top_idx = np.argsort(scores)[::-1][:top_k]
        return [(self.documents[i], float(scores[i])) for i in top_idx]


if __name__ == "__main__":
    db = CustomVectorDB(dimension=3)
    db.add([0.9, 0.1, 0.0], "Neural networks learn patterns from data.")
    db.add([0.1, 0.9, 0.0], "Vector databases index dense embeddings.")
    db.add([0.0, 0.1, 0.9], "Python powers modern AI workflows.")

    for doc, score in db.search([0.12, 0.88, 0.04], top_k=2):
        print(f"Score: {score:.4f} | Document: {doc}")