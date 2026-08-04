from rag.chain import rewrite_query
from rag.llm import get_llm
from rag.retriever import retrieve_relevant_chunks

llm = get_llm()
question = "what are the last words of the master"
rewritten = rewrite_query(question, llm)
print(f"Rewritten query: {rewritten}")

results = retrieve_relevant_chunks(rewritten, k=5)
for i, doc in enumerate(results):
    page = doc.metadata.get("page_number")
    print(f"--- Result {i+1} (Page {page}) ---")
    print(doc.page_content[:200])
    print()
