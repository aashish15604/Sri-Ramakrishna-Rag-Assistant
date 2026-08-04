"""
Vector store module.
Builds (or loads) a persistent ChromaDB vector store from multiple source
books: The Gospel of Sri Ramakrishna and the 5 volumes of Sri Sri
Ramakrishna Kathamrita. Each chunk carries a 'source' metadata field so
answers can cite which book/volume they came from.
"""

from langchain_community.vectorstores import Chroma
from ingest.pdf_loader import load_book_pdf
from ingest.chunking import chunk_documents
from ingest.embeddings import get_embedding_model

PERSIST_DIR = "chroma_db"

# Each entry: (file path, human-readable source label used in citations)
# NOTE: Gospel-Of-Sri-Ramakrishna.pdf (1122pp) was excluded -- it's a
# scanned/image-based PDF with no extractable text (confirmed via pypdf:
# metadata shows Creator "ScanFix(TM) Enhanced", and extract_text() returns
# empty for every page checked). Ingesting it would silently add empty
# chunks with zero retrieval value, so we're sticking with the 6 books
# that actually have real extractable text.
SOURCE_BOOKS = [
    ("data/THE GOSPEL OF SRI RAMAKRISHNA.pdf", "The Gospel of Sri Ramakrishna (Nikhilananda translation)"),
    ("volume-1-Kathamritha.pdf", "Sri Sri Ramakrishna Kathamrita, Vol. 1"),
    ("volume-2-Kathamritha.pdf", "Sri Sri Ramakrishna Kathamrita, Vol. 2"),
    ("volume-3-Kathamritha.pdf", "Sri Sri Ramakrishna Kathamrita, Vol. 3"),
    ("volume-4-Kathamritha.pdf", "Sri Sri Ramakrishna Kathamrita, Vol. 4"),
    ("volume-5-Kathamritha.pdf", "Sri Sri Ramakrishna Kathamrita, Vol. 5"),
]

# The 5 Kathamrita volumes not yet in the existing chroma_db (the Gospel
# was already ingested separately, so it's excluded here).
PENDING_BOOKS = [
    entry for entry in SOURCE_BOOKS
    if entry[0] != "data/THE GOSPEL OF SRI RAMAKRISHNA.pdf"
]


def add_books_to_vector_store(source_books):
    """
    Loads the given PDFs, tags them, chunks them, and ADDS them to the
    existing persisted ChromaDB store -- without touching or re-embedding
    documents that are already in it.
    """
    all_pages = []
    for pdf_path, source_name in source_books:
        pages = load_book_pdf(pdf_path, source_name)
        print(f"Loaded {len(pages)} pages from '{source_name}'")
        all_pages.extend(pages)

    chunks = chunk_documents(all_pages)
    embedding_model = get_embedding_model()

    vectordb = Chroma(
        persist_directory=PERSIST_DIR,
        embedding_function=embedding_model
    )
    vectordb.add_documents(chunks)
    print(f"Added {len(chunks)} chunks to existing ChromaDB at '{PERSIST_DIR}' "
          f"from {len(source_books)} book(s)")
    return vectordb


def build_vector_store(source_books=None):
    """
    Loads all configured source PDFs, tags each with its own book/volume
    label, chunks them, embeds, and persists to ChromaDB.
    """
    if source_books is None:
        source_books = SOURCE_BOOKS

    all_pages = []
    for pdf_path, source_name in source_books:
        pages = load_book_pdf(pdf_path, source_name)
        print(f"Loaded {len(pages)} pages from '{source_name}'")
        all_pages.extend(pages)

    chunks = chunk_documents(all_pages)
    embedding_model = get_embedding_model()

    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=PERSIST_DIR
    )
    print(f"Stored {len(chunks)} chunks in ChromaDB at '{PERSIST_DIR}' "
          f"across {len(source_books)} source books")
    return vectordb


def load_vector_store():
    embedding_model = get_embedding_model()
    vectordb = Chroma(
        persist_directory=PERSIST_DIR,
        embedding_function=embedding_model
    )
    return vectordb


if __name__ == "__main__":
    # Appends the 5 pending Kathamrita volumes to the existing chroma_db.
    # Use build_vector_store() instead if you ever need a full rebuild
    # from scratch (e.g. if chunking/embedding settings change).
    add_books_to_vector_store(PENDING_BOOKS)