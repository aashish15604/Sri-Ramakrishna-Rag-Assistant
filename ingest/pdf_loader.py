"""
PDF Loader for multi-source RAG (The Gospel of Sri Ramakrishna + Kathamrita volumes)
Extracts text page-by-page with page number + source metadata for citations.
"""

from langchain_community.document_loaders import PyPDFLoader
from pathlib import Path


def load_book_pdf(pdf_path: str, source_name: str):
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found at {pdf_path}")

    loader = PyPDFLoader(str(path))
    pages = loader.load()

    for i, doc in enumerate(pages):
        doc.metadata["source"] = source_name
        doc.metadata["page_number"] = i + 1

    return pages


def load_gospel_pdf(pdf_path: str):
    return load_book_pdf(pdf_path, "The Gospel of Sri Ramakrishna")


if __name__ == "__main__":
    docs = load_gospel_pdf("data/THE GOSPEL OF SRI RAMAKRISHNA.pdf")
    print(f"Loaded {len(docs)} pages")
    print("---- Sample page 0 ----")
    print(docs[0].page_content[:300])