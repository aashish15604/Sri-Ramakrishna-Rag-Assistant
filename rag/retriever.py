"""
Retriever module.
Loads the persisted ChromaDB vector store and performs semantic search
to find the most relevant chunks for a given user question.
"""

from ingest.vector_store import load_vector_store

def retrieve_relevant_chunks(query: str, k: int = 3):
    vectordb = load_vector_store()
    results = vectordb.similarity_search(query, k=k)
    return results


if __name__ == "__main__":
    query = "What did Sri Ramakrishna teach about renunciation?"
    results = retrieve_relevant_chunks(query)

    print(f"Query: {query}\n")
    for i, doc in enumerate(results):
        print(f"---- Result {i+1} (Page {doc.metadata.get('page_number')}) ----")
        print(doc.page_content[:400])
        print()
