from rag.retriever import retrieve_relevant_chunks

for query in ["Sri Ramakrishna final illness death", "Master passing away last days", "Master's death throat cancer"]:
    print(f"=== Query: {query} ===")
    results = retrieve_relevant_chunks(query, k=3)
    for i, doc in enumerate(results):
        page = doc.metadata.get("page_number")
        print(f"  Page {page}: {doc.page_content[:150]}")
    print()
