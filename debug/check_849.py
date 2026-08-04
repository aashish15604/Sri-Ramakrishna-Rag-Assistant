from ingest.pdf_loader import load_gospel_pdf

docs = load_gospel_pdf("data/THE GOSPEL OF SRI RAMAKRISHNA.pdf")
for i in [847, 848, 849, 850, 851]:
    print(f"=== Page index {i} (page_number {i+1}) ===")
    print(docs[i].page_content[:600])
    print()
