import sys
try:
    from pypdf import PdfReader
except ImportError:
    print("pypdf not installed - run: pip install pypdf")
    sys.exit(1)

reader = PdfReader("Gospel-Of-Sri-Ramakrishna.pdf")
print("Total pages:", len(reader.pages))
print("--- Metadata ---")
print(reader.metadata)
print("--- Page 0 text ---")
print(reader.pages[0].extract_text()[:800])
print("--- Page 1 text ---")
print(reader.pages[1].extract_text()[:800])
