from embeddings import EmbeddingModel
from retrieval import VectorStore
from generation import Generator

def load_documents(path):
    with open(path, "r") as f:
        return [line.strip() for line in f.readlines()]

def main():
    documents = load_documents("../data/documents.txt")

    embedder = EmbeddingModel()
    doc_embeddings = embedder.encode(documents)

    vector_store = VectorStore(doc_embeddings)

    generator = Generator()

    while True:
        question = input("\nAsk a question (or type 'exit'): ")

        if question.lower() == "exit":
            break

        query_embedding = embedder.encode([question])
        retrieved_docs = vector_store.search(query_embedding, documents)

        context = " ".join(retrieved_docs)

        answer = generator.generate(question, context)

        print("\nAnswer:")
        print(answer)

if __name__ == "__main__":
    main()
