import sys
try:
    from pypdf import PdfReader
except ImportError:
    print("pypdf not installed - run: pip install pypdf")
    sys.exit(1)

for fname in ["volume-1-Kathamritha.pdf", "volume-2-Kathamritha.pdf", "volume-3-Kathamritha.pdf", "volume-4-Kathamritha.pdf", "volume-5-Kathamritha.pdf"]:
    reader = PdfReader(fname)
    print(f"=== {fname} ===")
    print("Pages:", len(reader.pages))
    text = reader.pages[0].extract_text()
    print("Page 0 text length:", len(text))
    print("Sample:", text[:200])
    print()
