"""
Chunking module.
Splits loaded PDF pages into smaller overlapping text chunks so we can
generate focused embeddings and retrieve only relevant context later.
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter

def chunk_documents(pages, chunk_size=1000, chunk_overlap=200):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = splitter.split_documents(pages)
    return chunks


if __name__ == "__main__":
    from ingest.pdf_loader import load_gospel_pdf

    pages = load_gospel_pdf("data/THE GOSPEL OF SRI RAMAKRISHNA.pdf")
    chunks = chunk_documents(pages)

    print(f"Total pages: {len(pages)}")
    print(f"Total chunks: {len(chunks)}")
    print("---- Sample chunk 5 ----")
    print(chunks[5].page_content)
    print("---- Sample chunk 5 metadata ----")
    print(chunks[5].metadata)
