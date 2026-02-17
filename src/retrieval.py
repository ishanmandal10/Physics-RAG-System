import faiss
import numpy as np

class VectorStore:
    def __init__(self, embeddings):
        self.dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(np.array(embeddings))

    def search(self, query_embedding, documents, k=2):
        D, I = self.index.search(np.array(query_embedding), k)
        return [documents[i] for i in I[0]]
