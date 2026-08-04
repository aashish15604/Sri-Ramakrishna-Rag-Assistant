"""
Embeddings module.
Wraps a local sentence-transformers model so we can generate
vector embeddings for text chunks without needing a paid API.
"""

from langchain_community.embeddings import HuggingFaceEmbeddings

def get_embedding_model():
    """
    all-MiniLM-L6-v2: fast, free, 384-dimensional embeddings.
    Industry-standard choice for lightweight semantic search.
    """
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


if __name__ == "__main__":
    model = get_embedding_model()
    sample_text = "Employees receive twelve annual leaves."
    vector = model.embed_query(sample_text)
    print(f"Embedding length: {len(vector)}")
    print(f"First 10 values: {vector[:10]}")
