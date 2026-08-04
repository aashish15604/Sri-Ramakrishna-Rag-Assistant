from ingest.pdf_loader import load_gospel_pdf

docs = load_gospel_pdf("data/THE GOSPEL OF SRI RAMAKRISHNA.pdf")
for i in range(812, 820):
    print(f"=== Page index {i} (page_number {i+1}) ===")
    print(docs[i].page_content[:1000])
    print()
