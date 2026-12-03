import fitz  # PyMuPDF

def extract(path):
    doc = fitz.open(path)
    pages = [(i + 1, p.get_text("text").strip()) for i, p in enumerate(doc)]
    title = (doc.metadata or {}).get("title", "").strip()
    if not title:
        lines = [l.strip() for l in pages[0][1].split("\n") if len(l.strip()) > 8]
        title = lines[0][:120] if lines else "Untitled paper"
    return title, pages